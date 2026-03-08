import { Hono } from 'hono'
import { cors } from 'hono/cors'

// ── Bindings type ─────────────────────────────────────────────────────────────
type Env = {
  GENSPARK_TOKEN: string
}

const app = new Hono<{ Bindings: Env }>()
app.use('*', cors())

// ── In-memory store ──────────────────────────────────────────────────────────
interface Document {
  id: string
  name: string
  content: string
  category: string
  size: number
  fileType: string
  createdAt: string
  chunks: string[]
  embeddings: number[][]
}

interface Message {
  role: 'user' | 'assistant'
  content: string
  sources?: string[]
  timestamp: string
  type?: 'chat' | 'report'
}

const documents: Map<string, Document> = new Map()
const chatHistory: Message[] = []

const OPENAI_BASE_URL = 'https://www.genspark.ai/api/llm_proxy/v1'

// ── Helpers ───────────────────────────────────────────────────────────────────
function getApiKey(env: Env): string {
  return env.GENSPARK_TOKEN || ''
}

function chunkText(text: string, size = 500, overlap = 50): string[] {
  const chunks: string[] = []
  let i = 0
  while (i < text.length) {
    chunks.push(text.slice(i, i + size))
    i += size - overlap
  }
  return chunks
}

function cosineSim(a: number[], b: number[]): number {
  let dot = 0, na = 0, nb = 0
  for (let i = 0; i < a.length; i++) { dot += a[i]*b[i]; na += a[i]*a[i]; nb += b[i]*b[i] }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-8)
}

async function embed(texts: string[], apiKey: string): Promise<number[][]> {
  const res = await fetch(`${OPENAI_BASE_URL}/embeddings`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${apiKey}` },
    body: JSON.stringify({ model: 'text-embedding-3-small', input: texts }),
  })
  const data = await res.json() as any
  if (!data.data) throw new Error(data.error?.message || `Embedding failed (status ${res.status})`)
  return data.data.map((d: any) => d.embedding)
}

// ── TF-IDF keyword retrieval (fallback when embedding unavailable) ─────────────
function tokenize(text: string): string[] {
  // split on non-word chars, filter short tokens
  return text.toLowerCase()
    .split(/[\s\p{P}\u3000-\u303f\uff00-\uffef]+/u)
    .filter(t => t.length > 1)
}

function bm25Score(query: string, text: string): number {
  const qTokens = tokenize(query)
  const dTokens = tokenize(text)
  const dLen = dTokens.length
  const avgDLen = 400 // approximate average doc chunk length in tokens
  const k1 = 1.5, b = 0.75
  let score = 0
  const freq: Record<string, number> = {}
  dTokens.forEach(t => { freq[t] = (freq[t] || 0) + 1 })
  for (const qt of qTokens) {
    const f = freq[qt] || 0
    if (f === 0) continue
    const idf = Math.log(2) // simplified IDF
    const tf = (f * (k1 + 1)) / (f + k1 * (1 - b + b * dLen / avgDLen))
    score += idf * tf
  }
  return score
}

async function chatLLM(messages: { role: string; content: string }[], apiKey: string, stream = false) {
  return fetch(`${OPENAI_BASE_URL}/chat/completions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${apiKey}` },
    body: JSON.stringify({ model: 'gpt-5-mini', messages, stream }),
  })
}

// ── API: stats ────────────────────────────────────────────────────────────────
app.get('/api/stats', (c) => {
  const docs = Array.from(documents.values())
  return c.json({
    totalDocs: docs.length,
    totalChunks: docs.reduce((s, d) => s + d.chunks.length, 0),
    categories: new Set(docs.map(d => d.category)).size,
    chatCount: chatHistory.filter(m => m.role === 'user').length,
  })
})

// ── API: documents ────────────────────────────────────────────────────────────
app.get('/api/documents', (c) => {
  return c.json(Array.from(documents.values()).map(d => ({
    id: d.id, name: d.name, category: d.category, fileType: d.fileType,
    size: d.size, createdAt: d.createdAt, chunkCount: d.chunks.length,
    preview: d.content.slice(0, 120) + '...',
  })))
})

app.post('/api/documents', async (c) => {
  try {
    const { name, content, category, fileType } = await c.req.json()
    if (!name || !content) return c.json({ error: 'name and content required' }, 400)
    const apiKey = getApiKey(c.env)
    const chunks = chunkText(content)
    // Try embedding, fall back gracefully
    let embeddings: number[][] = []
    let embeddingMode = 'keyword'
    try {
      embeddings = await embed(chunks, apiKey)
      embeddingMode = 'vector'
    } catch (_) {
      // Embedding unavailable, use keyword retrieval
    }
    const doc: Document = {
      id: crypto.randomUUID(), name, content,
      category: category || '通用',
      fileType: fileType || 'text',
      size: new TextEncoder().encode(content).length,
      createdAt: new Date().toISOString(),
      chunks, embeddings,
    }
    documents.set(doc.id, doc)
    return c.json({ id: doc.id, name: doc.name, chunkCount: chunks.length, mode: embeddingMode })
  } catch (e: any) { return c.json({ error: e.message }, 500) }
})

app.delete('/api/documents/:id', (c) => {
  const id = c.req.param('id')
  if (!documents.has(id)) return c.json({ error: 'Not found' }, 404)
  documents.delete(id)
  return c.json({ success: true })
})

// ── API: chat history ─────────────────────────────────────────────────────────
app.get('/api/chat/history', (c) => c.json(chatHistory.slice(-100)))
app.delete('/api/chat/history', (c) => { chatHistory.length = 0; return c.json({ success: true }) })

// ── API: chat (SSE streaming) ─────────────────────────────────────────────────
app.post('/api/chat', async (c) => {
  try {
    const { question } = await c.req.json()
    if (!question) return c.json({ error: 'question required' }, 400)
    const apiKey = getApiKey(c.env)

    const scored: { text: string; docName: string; score: number }[] = []
    // Try vector retrieval first, fall back to BM25
    let useVector = false
    let qEmb: number[] | null = null
    try {
      const embs = await embed([question], apiKey)
      if (embs && embs[0] && embs[0].length > 0) {
        qEmb = embs[0]
        useVector = true
      }
    } catch (_) { /* fall back to keyword */ }

    for (const doc of documents.values()) {
      for (let i = 0; i < doc.chunks.length; i++) {
        let score: number
        if (useVector && qEmb && doc.embeddings[i] && doc.embeddings[i].length > 0) {
          score = cosineSim(qEmb, doc.embeddings[i])
        } else {
          score = bm25Score(question, doc.chunks[i])
        }
        scored.push({ text: doc.chunks[i], docName: doc.name, score })
      }
    }
    scored.sort((a, b) => b.score - a.score)
    const topK = scored.slice(0, 5)
    const context = topK.length > 0
      ? topK.map((s, i) => `[${i+1}] 来源: ${s.docName}\n${s.text}`).join('\n\n')
      : '（知识库中暂无相关文档）'
    const sources = [...new Set(topK.map(s => s.docName))]

    const systemPrompt = `你是一个专业的知识库问答助手。请根据以下检索到的知识库内容回答用户问题。回答要简洁准确，如果知识库中没有相关内容，请诚实告知。\n\n知识库内容：\n${context}`
    const messages = [
      { role: 'system', content: systemPrompt },
      ...chatHistory.slice(-6).map(m => ({ role: m.role, content: m.content })),
      { role: 'user', content: question },
    ]
    chatHistory.push({ role: 'user', content: question, timestamp: new Date().toISOString() })

    const upstream = await chatLLM(messages, apiKey, true)
    if (!upstream.body) throw new Error('No stream body')

    // Check if LLM responded with error
    if (!upstream.ok) {
      const errBody = await upstream.text()
      let errMsg = `LLM服务暂时不可用 (${upstream.status})`
      try { errMsg = JSON.parse(errBody).detail || errMsg } catch {}
      const fallback = `抱歉，AI服务暂时不可用。已找到以下相关文档：\n\n${
        topK.slice(0,3).map((s, i) => `**${i+1}. 来源: ${s.docName}**\n${s.text.slice(0, 200)}...`).join('\n\n')
      }\n\n_提示：${errMsg}_`
      chatHistory.push({ role: 'user', content: question, timestamp: new Date().toISOString() })
      chatHistory.push({ role: 'assistant', content: fallback, sources, timestamp: new Date().toISOString() })
      const enc = new TextEncoder()
      const { readable: r2, writable: w2 } = new TransformStream()
      const wr2 = w2.getWriter()
      wr2.write(enc.encode(`data: ${JSON.stringify({ type: 'sources', sources })}\n\n`))
      wr2.write(enc.encode(`data: ${JSON.stringify({ type: 'token', token: fallback })}\n\n`))
      wr2.write(enc.encode(`data: ${JSON.stringify({ type: 'done' })}\n\n`))
      wr2.close()
      return new Response(r2, { headers: { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', 'Access-Control-Allow-Origin': '*' } })
    }

    let fullAnswer = ''
    const { readable, writable } = new TransformStream()
    const writer = writable.getWriter()
    const encoder = new TextEncoder()
    writer.write(encoder.encode(`data: ${JSON.stringify({ type: 'sources', sources })}\n\n`));

    (async () => {
      const reader = upstream.body!.getReader()
      const dec = new TextDecoder()
      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        for (const line of dec.decode(value).split('\n').filter(l => l.startsWith('data:'))) {
          const payload = line.slice(5).trim()
          if (payload === '[DONE]') continue
          try {
            const token = JSON.parse(payload).choices?.[0]?.delta?.content || ''
            if (token) { fullAnswer += token; writer.write(encoder.encode(`data: ${JSON.stringify({ type: 'token', token })}\n\n`)) }
          } catch {}
        }
      }
      chatHistory.push({ role: 'assistant', content: fullAnswer, sources, timestamp: new Date().toISOString() })
      writer.write(encoder.encode(`data: ${JSON.stringify({ type: 'done' })}\n\n`))
      writer.close()
    })()

    return new Response(readable, {
      headers: { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', 'Access-Control-Allow-Origin': '*' },
    })
  } catch (e: any) { return c.json({ error: e.message }, 500) }
})

// ── API: generate report (SSE) ────────────────────────────────────────────────
app.post('/api/report', async (c) => {
  try {
    const { reportType } = await c.req.json()
    const docs = Array.from(documents.values())
    if (!docs.length) return c.json({ error: '知识库为空，请先上传文档' }, 400)
    const apiKey = getApiKey(c.env)

    const docSummaries = docs.map(d => `【${d.name}】(${d.category})\n${d.content.slice(0, 600)}`).join('\n\n---\n\n')
    const reportPrompts: Record<string, string> = {
      summary: `请为以下知识库内容生成一份完整的综合摘要报告，包括：\n1. 知识库整体概况\n2. 各文档核心内容摘要\n3. 主要知识点归纳\n4. 内容分类与主题分布\n\n请用Markdown格式输出，结构清晰。`,
      analysis: `请对以下知识库内容进行深度分析报告，包括：\n1. 内容覆盖度分析\n2. 关键信息提取\n3. 知识关联性分析\n4. 存在的信息空白或不足\n5. 改进建议\n\n请用Markdown格式输出。`,
      extract: `请从以下知识库内容中提取关键信息报告，包括：\n1. 高频关键词（Top 20）\n2. 核心概念与定义\n3. 重要数据与事实\n4. 行动项与建议\n\n请用Markdown格式输出。`,
    }

    const prompt = reportPrompts[reportType] || reportPrompts.summary
    const systemPrompt = `你是一个专业的知识分析师，擅长从文档中提炼关键信息并生成结构化报告。\n\n知识库内容如下：\n\n${docSummaries}`
    const messages = [{ role: 'system', content: systemPrompt }, { role: 'user', content: prompt }]

    const upstream = await chatLLM(messages, apiKey, true)
    if (!upstream.body) throw new Error('No stream body')

    // Check if LLM responded with error
    if (!upstream.ok) {
      const errBody = await upstream.text()
      let errMsg = `AI服务暂不可用 (${upstream.status})`
      try { errMsg = JSON.parse(errBody).detail || errMsg } catch {}
      const fallbackReport = `# 知识库报告（离线摘要）\n\n> ⚠️ AI生成服务暂时不可用：${errMsg}\n\n以下是知识库原始内容摘要：\n\n${
        docs.map((d, i) => `## ${i+1}. ${d.name}\n**分类：** ${d.category} | **大小：** ${Math.round(d.size/1024*10)/10}KB\n\n${d.content.slice(0,500)}${d.content.length>500?'...':''}`).join('\n\n---\n\n')
      }`
      const enc = new TextEncoder()
      const { readable: r2, writable: w2 } = new TransformStream()
      const wr2 = w2.getWriter()
      wr2.write(enc.encode(`data: ${JSON.stringify({ type: 'start', reportType })}\n\n`))
      wr2.write(enc.encode(`data: ${JSON.stringify({ type: 'token', token: fallbackReport })}\n\n`))
      wr2.write(enc.encode(`data: ${JSON.stringify({ type: 'done' })}\n\n`))
      wr2.close()
      chatHistory.push({ role: 'assistant', content: fallbackReport, timestamp: new Date().toISOString(), type: 'report' })
      return new Response(r2, { headers: { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', 'Access-Control-Allow-Origin': '*' } })
    }

    let fullReport = ''
    const { readable, writable } = new TransformStream()
    const writer = writable.getWriter()
    const encoder = new TextEncoder()
    writer.write(encoder.encode(`data: ${JSON.stringify({ type: 'start', reportType })}\n\n`));

    (async () => {
      const reader = upstream.body!.getReader()
      const dec = new TextDecoder()
      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        for (const line of dec.decode(value).split('\n').filter(l => l.startsWith('data:'))) {
          const payload = line.slice(5).trim()
          if (payload === '[DONE]') continue
          try {
            const token = JSON.parse(payload).choices?.[0]?.delta?.content || ''
            if (token) { fullReport += token; writer.write(encoder.encode(`data: ${JSON.stringify({ type: 'token', token })}\n\n`)) }
          } catch {}
        }
      }
      chatHistory.push({ role: 'assistant', content: fullReport, timestamp: new Date().toISOString(), type: 'report' })
      writer.write(encoder.encode(`data: ${JSON.stringify({ type: 'done' })}\n\n`))
      writer.close()
    })()

    return new Response(readable, {
      headers: { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', 'Access-Control-Allow-Origin': '*' },
    })
  } catch (e: any) { return c.json({ error: e.message }, 500) }
})

// ── API: vision (image OCR via LLM) ──────────────────────────────────────────
app.post('/api/vision', async (c) => {
  try {
    const { image, fileName } = await c.req.json()
    const apiKey = getApiKey(c.env)
    const res = await fetch(`${OPENAI_BASE_URL}/chat/completions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${apiKey}` },
      body: JSON.stringify({
        model: 'gpt-5-mini',
        messages: [{
          role: 'user',
          content: [
            { type: 'text', text: `请详细描述并提取这张图片（文件名：${fileName}）中的所有文字内容、数据、图表信息。如果有表格请转为文字描述，如果有图表请说明其内容。输出格式为纯文本，便于后续检索。` },
            { type: 'image_url', image_url: { url: image } }
          ]
        }],
        max_tokens: 2000,
      }),
    })
    const data = await res.json() as any
    const text = data.choices?.[0]?.message?.content || `[图片文件: ${fileName}]`
    return c.json({ text })
  } catch (e: any) {
    return c.json({ text: `[图片文件解析失败: ${e.message}]` })
  }
})

// ── API: parse file (PDF / Word / Excel) ──────────────────────────────────────
app.post('/api/parse-file', async (c) => {
  try {
    const { fileName, fileType, data } = await c.req.json()
    // Convert base64 back to buffer
    const binaryStr = atob(data)
    const bytes = new Uint8Array(binaryStr.length)
    for (let i = 0; i < binaryStr.length; i++) bytes[i] = binaryStr.charCodeAt(i)

    let text = ''

    if (fileType === 'pdf') {
      // For PDF: ask LLM to describe what it can based on file name, and extract raw text heuristically
      // Since we can't run pdf-parse in CF Workers, we extract readable ASCII from the binary
      const rawText = new TextDecoder('utf-8', { fatal: false }).decode(bytes)
      // Extract readable text sequences (length > 3)
      const readable = rawText.match(/[\x20-\x7E\u4e00-\u9fff]{4,}/g) || []
      text = readable.join(' ').slice(0, 8000)
      if (text.length < 100) {
        text = `[PDF文件: ${fileName}，内容提取有限，请尝试将PDF另存为文本格式后重新上传]`
      }
    } else if (['doc', 'docx'].includes(fileType)) {
      // Extract readable text from Word XML
      const rawText = new TextDecoder('utf-8', { fatal: false }).decode(bytes)
      const xmlTexts = rawText.match(/<w:t[^>]*>([^<]+)<\/w:t>/g) || []
      if (xmlTexts.length > 0) {
        text = xmlTexts.map(t => t.replace(/<[^>]+>/g, '')).join(' ')
      } else {
        const readable = rawText.match(/[\x20-\x7E\u4e00-\u9fff]{4,}/g) || []
        text = readable.join(' ').slice(0, 8000)
      }
      if (!text.trim()) text = `[Word文件: ${fileName}，请尝试将内容复制后粘贴]`
    } else if (['xls', 'xlsx'].includes(fileType)) {
      // Extract readable text from Excel XML
      const rawText = new TextDecoder('utf-8', { fatal: false }).decode(bytes)
      const cells = rawText.match(/<t>([^<]+)<\/t>/g) || []
      if (cells.length > 0) {
        text = cells.map(t => t.replace(/<[^>]+>/g, '')).join('\t')
      } else {
        const readable = rawText.match(/[\x20-\x7E\u4e00-\u9fff]{3,}/g) || []
        text = readable.filter(s => !s.startsWith('PK') && !s.includes('<?xml')).join(' ').slice(0, 8000)
      }
      if (!text.trim()) text = `[Excel文件: ${fileName}，请尝试将内容另存为CSV后上传]`
    }

    return c.json({ text: text || `[文件: ${fileName}，内容解析为空]` })
  } catch (e: any) {
    return c.json({ text: `[文件解析失败: ${e.message}]` })
  }
})

// ── API: dashboard generation ─────────────────────────────────────────────────
app.post('/api/dashboard', async (c) => {
  try {
    const { docIds, dashType = 'auto' } = await c.req.json()
    const apiKey = getApiKey(c.env)

    if (!docIds || !docIds.length) {
      return c.json({ error: 'No documents specified' }, 400)
    }

    // Gather document content
    const docs: Document[] = []
    for (const id of docIds) {
      const doc = documents.get(id)
      if (doc) docs.push(doc)
    }

    if (!docs.length) {
      return c.json({ error: 'No documents found' }, 404)
    }

    const combinedContent = docs.map(d => `【${d.name}】(${d.category})\n${d.content}`).join('\n\n---\n\n')

    const typePrompts: Record<string, string> = {
      auto: '请智能识别文档类型并生成最适合的仪表盘结构',
      credit: '请按照信贷分析报告格式生成仪表盘，包含融资条款、财务指标、风险评估等',
      report: '请按照数据报告格式生成仪表盘，包含核心数据、趋势分析、关键发现等',
      general: '请按照通用摘要格式生成仪表盘，包含文档概览、核心要点、关键信息等'
    }

    const systemPrompt = `你是一个专业的数据仪表盘生成器。请分析以下文档内容，生成一个结构化的JSON仪表盘数据。

要求：
1. 输出严格的JSON格式，不要包含任何markdown代码块标记
2. JSON结构如下：
{
  "title": "文档/项目名称",
  "subtitle": "简短描述（公司名、日期、类型等）",
  "tags": ["标签1", "标签2"],
  "sections": [
    {
      "id": "overview",
      "label": "概览",
      "icon": "fa-home",
      "blocks": [
        {
          "type": "hero_band",
          "title": "主标题",
          "subtitle": "副标题",
          "tags": ["标签"],
          "kpis": [{"value":"$2M","label":"设施规模","sub":"备注","status":"ok"}]
        },
        {
          "type": "kv_grid",
          "title": "关键信息",
          "items": [{"k":"键","v":"值"}]
        },
        {
          "type": "cards_row",
          "items": [{"ico":"💰","bg":"#eff6ff","color":"#2563eb","value":"$4.26M","label":"收入","trend":"↑19%","trendType":"up"}]
        },
        {
          "type": "table",
          "title": "详细数据",
          "badge": "已验证",
          "badgeColor": "#d1fae5",
          "badgeTextColor": "#059669",
          "cols": ["列1","列2"],
          "rows": [["值1","值2"]]
        },
        {
          "type": "risk_list",
          "title": "风险评估",
          "items": [{"level":"hi","title":"风险名","desc":"描述"}]
        },
        {
          "type": "timeline",
          "title": "关键时间线",
          "items": [{"date":"2024-01","title":"事件","desc":"描述","color":"#2563eb"}]
        }
      ]
    }
  ],
  "ai_chips": ["总结核心条款", "评估风险等级", "分析财务健康度", "列出关键日期"]
}

3. sections 至少包含 3 个，最多 6 个有意义的板块
4. 每个 section 包含 2-5 个 blocks
5. 数据要从文档中真实提取，不要虚构
6. ${typePrompts[dashType] || typePrompts.auto}

文档内容：
${combinedContent.slice(0, 8000)}`

    const userMessage = '请根据上述文档内容生成Dashboard JSON，仅输出JSON，不要markdown包装'

    // Stream SSE response
    const { readable, writable } = new TransformStream()
    const writer = writable.getWriter()
    const encoder = new TextEncoder()

    const streamResponse = new Response(readable, {
      headers: { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', 'Access-Control-Allow-Origin': '*' },
    })

    ;(async () => {
      try {
        const upstream = await chatLLM([
          { role: 'system', content: systemPrompt },
          { role: 'user', content: userMessage }
        ], apiKey, true)

        if (!upstream.ok) {
          writer.write(encoder.encode(`data: ${JSON.stringify({ type: 'error', message: 'LLM service unavailable' })}\n\n`))
          writer.write(encoder.encode(`data: ${JSON.stringify({ type: 'done' })}\n\n`))
          writer.close()
          return
        }

        const reader = upstream.body!.getReader()
        const dec = new TextDecoder()
        let fullText = ''

        while (true) {
          const { done, value } = await reader.read()
          if (done) break
          const chunk = dec.decode(value, { stream: true })
          const lines = chunk.split('\n')
          for (const line of lines) {
            if (!line.startsWith('data:')) continue
            const raw = line.slice(5).trim()
            if (raw === '[DONE]') continue
            try {
              const obj = JSON.parse(raw)
              const token = obj.choices?.[0]?.delta?.content || ''
              if (token) {
                fullText += token
                writer.write(encoder.encode(`data: ${JSON.stringify({ type: 'token', token })}\n\n`))
              }
            } catch {}
          }
        }
        writer.write(encoder.encode(`data: ${JSON.stringify({ type: 'done', fullText })}\n\n`))
      } catch (e: any) {
        writer.write(encoder.encode(`data: ${JSON.stringify({ type: 'error', message: e.message })}\n\n`))
        writer.write(encoder.encode(`data: ${JSON.stringify({ type: 'done' })}\n\n`))
      } finally {
        writer.close()
      }
    })()

    return streamResponse
  } catch (e: any) {
    return c.json({ error: e.message }, 500)
  }
})

// ── API: document detail ──────────────────────────────────────────────────────
app.get('/api/documents/:id', (c) => {
  const id = c.req.param('id')
  const doc = documents.get(id)
  if (!doc) return c.json({ error: 'Not found' }, 404)
  return c.json({ id: doc.id, name: doc.name, category: doc.category, fileType: doc.fileType, size: doc.size, createdAt: doc.createdAt, chunkCount: doc.chunks.length, content: doc.content.slice(0, 3000) })
})

// ── Dashboard Page ────────────────────────────────────────────────────────────
app.get('/dashboard', (c) => {
  return c.html(`<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>智能 Dashboard 生成器</title>
<link href="https://cdn.jsdelivr.net/npm/@fortawesome/fontawesome-free@6.4.0/css/all.min.css" rel="stylesheet"/>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<style>
:root{
  --bg:#f7f8fa;--card:#fff;--border:#e8eaed;
  --tp:#1a1d23;--ts:#6b7280;--tm:#9ca3af;
  --accent:#2563eb;--al:#eff6ff;--ah:#1d4ed8;
  --green:#10b981;--gl:#ecfdf5;
  --orange:#f59e0b;--ol:#fffbeb;
  --red:#ef4444;--rl:#fef2f2;
  --purple:#8b5cf6;--pl:#f5f3ff;
}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,sans-serif;background:var(--bg);color:var(--tp);min-height:100vh;font-size:14px}
::-webkit-scrollbar{width:5px;height:5px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px}

/* ── TOP NAV ── */
.top-nav{background:var(--card);border-bottom:1px solid var(--border);padding:0 28px;display:flex;align-items:center;justify-content:space-between;height:56px;position:sticky;top:0;z-index:100}
.nav-brand{display:flex;align-items:center;gap:10px;text-decoration:none}
.nav-brand-ico{width:32px;height:32px;background:linear-gradient(135deg,var(--purple),var(--accent));border-radius:9px;display:flex;align-items:center;justify-content:center;color:#fff;font-size:14px}
.nav-brand-txt{font-size:15px;font-weight:700;color:var(--tp)}
.nav-right{display:flex;align-items:center;gap:10px}
.btn-sm{padding:6px 14px;border-radius:8px;font-size:13px;font-weight:500;cursor:pointer;display:inline-flex;align-items:center;gap:6px;border:1px solid var(--border);background:var(--card);color:var(--ts);transition:all .15s}
.btn-sm:hover{border-color:var(--accent);color:var(--accent)}
.btn-sm.primary{background:var(--purple);color:#fff;border-color:var(--purple)}
.btn-sm.primary:hover{background:#7c3aed;border-color:#7c3aed}

/* ── UPLOAD PHASE ── */
#phase-upload{min-height:calc(100vh - 56px);display:flex;align-items:center;justify-content:center;padding:40px 20px}
.upload-center{width:100%;max-width:680px}
.upload-hero{text-align:center;margin-bottom:32px}
.upload-hero-ico{width:72px;height:72px;background:linear-gradient(135deg,var(--purple) 0%,var(--accent) 100%);border-radius:20px;display:inline-flex;align-items:center;justify-content:center;color:#fff;font-size:28px;margin-bottom:18px;box-shadow:0 10px 30px rgba(139,92,246,.3)}
.upload-hero h1{font-size:26px;font-weight:800;margin-bottom:8px}
.upload-hero p{font-size:14px;color:var(--ts);line-height:1.6;max-width:460px;margin:0 auto}

/* Type selector */
.type-select{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-bottom:20px}
.type-card{border:1.5px solid var(--border);border-radius:10px;padding:12px 10px;cursor:pointer;transition:all .15s;text-align:center;background:var(--card)}
.type-card:hover{border-color:var(--purple)}
.type-card.sel{border-color:var(--purple);background:var(--pl)}
.type-card .tc-ico{font-size:20px;margin-bottom:5px}
.type-card .tc-t{font-size:12px;font-weight:600;color:var(--tp)}
.type-card .tc-s{font-size:10.5px;color:var(--ts);margin-top:2px;line-height:1.3}

/* Drop zone */
.drop-zone{border:2px dashed var(--border);border-radius:14px;padding:32px 24px;text-align:center;cursor:pointer;transition:all .2s;background:var(--card);position:relative;margin-bottom:16px}
.drop-zone:hover,.drop-zone.drag{border-color:var(--purple);background:var(--pl)}
.drop-zone input[type=file]{position:absolute;inset:0;opacity:0;cursor:pointer;width:100%;height:100%}
.drop-ico{font-size:36px;color:var(--tm);margin-bottom:12px}
.drop-t{font-size:15px;font-weight:600;margin-bottom:5px}
.drop-s{font-size:12.5px;color:var(--ts)}
.drop-formats{display:flex;flex-wrap:wrap;gap:5px;justify-content:center;margin-top:10px}
.fmt-tag{background:var(--bg);border:1px solid var(--border);border-radius:5px;padding:2px 8px;font-size:11px;color:var(--ts);font-weight:500}

/* File list */
.file-list{display:flex;flex-direction:column;gap:8px;margin-bottom:16px}
.file-item{display:flex;align-items:center;gap:10px;background:var(--card);border:1px solid var(--border);border-radius:10px;padding:10px 14px}
.file-item-ico{width:34px;height:34px;border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:15px;flex-shrink:0}
.file-item-name{flex:1;font-size:13px;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.file-item-sz{font-size:11.5px;color:var(--ts);white-space:nowrap}
.file-item-del{width:22px;height:22px;border:none;background:none;cursor:pointer;color:var(--tm);border-radius:5px;display:flex;align-items:center;justify-content:center;font-size:11px}
.file-item-del:hover{background:var(--rl);color:var(--red)}

.upload-btn{width:100%;padding:13px;background:linear-gradient(135deg,var(--purple),var(--accent));color:#fff;border:none;border-radius:12px;font-size:15px;font-weight:700;cursor:pointer;display:flex;align-items:center;justify-content:center;gap:8px;transition:opacity .15s}
.upload-btn:hover{opacity:.92}
.upload-btn:disabled{opacity:.5;cursor:not-allowed}

/* ── GENERATING PHASE ── */
#phase-generating{display:none;min-height:calc(100vh - 56px);align-items:center;justify-content:center;padding:40px 20px}
.gen-card{background:var(--card);border:1px solid var(--border);border-radius:20px;padding:44px 48px;max-width:520px;width:100%;text-align:center;box-shadow:0 8px 40px rgba(0,0,0,.06)}
.gen-spinner-wrap{position:relative;width:80px;height:80px;margin:0 auto 24px}
.gen-spinner{width:80px;height:80px;border:5px solid var(--pl);border-top-color:var(--purple);border-radius:50%;animation:spin .8s linear infinite}
.gen-spinner-inner{position:absolute;inset:14px;background:linear-gradient(135deg,var(--purple),var(--accent));border-radius:50%;display:flex;align-items:center;justify-content:center;color:#fff;font-size:18px}
@keyframes spin{to{transform:rotate(360deg)}}
.gen-title{font-size:20px;font-weight:800;margin-bottom:6px}
.gen-status{font-size:13.5px;color:var(--ts);margin-bottom:28px;min-height:20px}
.gen-steps{text-align:left;margin-bottom:24px;background:var(--bg);border-radius:12px;padding:4px 0}
.gen-step{display:flex;align-items:center;gap:12px;padding:10px 16px;font-size:13px;color:var(--ts);border-bottom:1px solid var(--border)}
.gen-step:last-child{border-bottom:none}
.gen-step.active{color:var(--purple);font-weight:600;background:var(--pl)}
.gen-step.done{color:var(--green)}
.gen-step .step-icon{width:24px;height:24px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:12px;flex-shrink:0;background:var(--border);color:var(--tm)}
.gen-step.active .step-icon{background:var(--purple);color:#fff;animation:pulse .6s ease-in-out infinite alternate}
.gen-step.done .step-icon{background:var(--green);color:#fff}
@keyframes pulse{from{box-shadow:0 0 0 0 rgba(139,92,246,.4)}to{box-shadow:0 0 0 6px rgba(139,92,246,0)}}
.gen-step-txt{flex:1}
.gen-step-lbl{font-weight:600;margin-bottom:1px}
.gen-step-sub{font-size:11px;color:var(--ts);font-weight:400}
.gen-prog-wrap{margin-bottom:8px}
.gen-prog-bar-bg{height:8px;background:var(--bg);border-radius:4px;overflow:hidden;border:1px solid var(--border)}
.gen-prog-bar{height:100%;background:linear-gradient(90deg,var(--purple),var(--accent));border-radius:4px;transition:width .5s ease;width:0%}
.gen-pct{font-size:12px;color:var(--ts);text-align:right;margin-top:4px}

/* ── DASHBOARD PHASE ── */
#phase-dashboard{display:none;flex-direction:column;min-height:calc(100vh - 56px)}
.dash-header{background:var(--card);border-bottom:1px solid var(--border);padding:0 24px}
.dash-header-inner{display:flex;align-items:center;justify-content:space-between;padding:12px 0}
.dash-doc-title{font-size:17px;font-weight:800;color:var(--tp)}
.dash-doc-sub{font-size:12px;color:var(--ts);margin-top:2px}
.dash-tags{display:flex;gap:6px;margin-top:6px;flex-wrap:wrap}
.dash-tag{background:var(--pl);color:var(--purple);font-size:11px;padding:2px 9px;border-radius:20px;font-weight:500}
.dash-actions{display:flex;gap:8px;align-items:center}

/* Subnav tabs */
.dash-subnav{background:var(--card);border-bottom:1px solid var(--border);padding:0 24px;display:flex;gap:2px;overflow-x:auto}
.dash-tab{padding:10px 16px;font-size:13px;font-weight:500;cursor:pointer;border-bottom:2px solid transparent;color:var(--ts);transition:all .15s;white-space:nowrap;display:flex;align-items:center;gap:6px}
.dash-tab.active{color:var(--purple);border-bottom-color:var(--purple);font-weight:700}
.dash-tab:hover:not(.active){color:var(--tp)}

/* 3-column layout */
.dash-body{flex:1;display:flex;overflow:hidden;height:calc(100vh - 56px - 65px - 45px)}

/* Left nav */
.dash-leftnav{width:200px;min-width:200px;background:var(--card);border-right:1px solid var(--border);overflow-y:auto;flex-shrink:0;padding:8px 0}
.leftnav-sec{padding:14px 14px 5px;font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.08em;color:var(--tm)}
.leftnav-item{padding:8px 16px;font-size:13px;cursor:pointer;color:var(--ts);transition:all .12s;border-left:3px solid transparent;display:flex;align-items:center;gap:8px}
.leftnav-item:hover{background:var(--bg);color:var(--tp)}
.leftnav-item.active{background:var(--pl);color:var(--purple);border-left-color:var(--purple);font-weight:600}
.leftnav-item i{width:16px;text-align:center;font-size:12px;opacity:.7}

/* Main content */
.dash-main{flex:1;overflow-y:auto;padding:24px}
.dash-section-wrap{display:none}
.dash-section-wrap.active{display:block}

/* Hero band */
.hero-band{background:linear-gradient(135deg,#1e3a5f 0%,#0f2340 100%);border-radius:14px;padding:24px 28px;margin-bottom:18px;color:#fff}
.hero-band h2{font-size:22px;font-weight:800;margin-bottom:4px}
.hero-band .hero-meta{font-size:12px;color:rgba(255,255,255,.65);margin-bottom:16px;display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.hero-badge{background:rgba(255,255,255,.12);border-radius:20px;padding:3px 10px;font-size:11px;font-weight:500}
.hero-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;margin-top:14px}
.hero-kpi{background:rgba(255,255,255,.08);border-radius:10px;padding:12px 14px;border:1px solid rgba(255,255,255,.1)}
.hero-kpi-v{font-size:22px;font-weight:800;line-height:1;margin-bottom:4px}
.hero-kpi-l{font-size:11px;color:rgba(255,255,255,.6);margin-bottom:5px}
.hero-kpi-sub{font-size:11px;color:rgba(255,255,255,.45)}
.kpi-badge{display:inline-flex;align-items:center;gap:3px;font-size:10px;padding:2px 7px;border-radius:20px;font-weight:600;margin-top:4px}
.kpi-ok{background:rgba(16,185,129,.2);color:#6ee7b7}
.kpi-warn{background:rgba(245,158,11,.2);color:#fcd34d}
.kpi-bad{background:rgba(239,68,68,.2);color:#fca5a5}

/* Cards row */
.cards-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin-bottom:16px}
.metric-card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:14px 16px}
.metric-ico{width:34px;height:34px;border-radius:9px;display:flex;align-items:center;justify-content:center;font-size:16px;margin-bottom:10px}
.metric-val{font-size:22px;font-weight:800;line-height:1;margin-bottom:4px}
.metric-lbl{font-size:11px;color:var(--ts);margin-bottom:4px}
.metric-trend{font-size:11.5px;font-weight:600}
.trend-up{color:var(--green)}.trend-dn{color:var(--red)}.trend-nt{color:var(--ts)}

/* KV grid */
.kv-grid{display:grid;grid-template-columns:1fr 1fr;background:var(--card);border:1px solid var(--border);border-radius:12px;overflow:hidden;margin-bottom:16px}
.kv-item{padding:11px 16px;border-bottom:1px solid var(--border);border-right:1px solid var(--border)}
.kv-item:nth-child(2n){border-right:none}
.kv-item:nth-last-child(-n+2){border-bottom:none}
.kv-k{font-size:11px;color:var(--ts);margin-bottom:3px}
.kv-v{font-size:13px;font-weight:600;color:var(--tp)}

/* Table card */
.table-card{background:var(--card);border:1px solid var(--border);border-radius:12px;overflow:hidden;margin-bottom:16px}
.table-head{padding:12px 16px;border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between}
.table-head-t{font-size:13px;font-weight:700}
.t-badge{font-size:11px;padding:2px 8px;border-radius:20px;font-weight:600}
.data-table{width:100%;border-collapse:collapse;font-size:12.5px}
.data-table th{padding:9px 14px;text-align:left;font-size:11px;font-weight:700;color:var(--tm);text-transform:uppercase;letter-spacing:.04em;border-bottom:1px solid var(--border);background:var(--bg)}
.data-table td{padding:10px 14px;border-bottom:1px solid var(--border)}
.data-table tr:last-child td{border-bottom:none}
.data-table tr:hover td{background:rgba(139,92,246,.03)}

/* Risk list */
.risk-list{display:flex;flex-direction:column;gap:8px;margin-bottom:16px}
.risk-item{display:flex;align-items:flex-start;gap:12px;background:var(--card);border:1px solid var(--border);border-radius:10px;padding:12px 14px}
.risk-dot{width:9px;height:9px;border-radius:50%;flex-shrink:0;margin-top:4px}
.risk-hi{background:var(--red)}.risk-md{background:var(--orange)}.risk-lo{background:var(--green)}
.risk-body-t{font-size:13px;font-weight:600;margin-bottom:3px}
.risk-body-s{font-size:12px;color:var(--ts);line-height:1.5}

/* Timeline */
.timeline{background:var(--card);border:1px solid var(--border);border-radius:12px;overflow:hidden;margin-bottom:16px}
.tl-item{display:flex;align-items:flex-start;gap:14px;padding:12px 16px;border-bottom:1px solid var(--border)}
.tl-item:last-child{border-bottom:none}
.tl-dot{width:10px;height:10px;border-radius:50%;flex-shrink:0;margin-top:4px}
.tl-date{font-size:11px;color:var(--ts);min-width:72px;flex-shrink:0}
.tl-t{font-size:13px;font-weight:600;margin-bottom:2px}
.tl-s{font-size:12px;color:var(--ts)}

/* Section title */
.section-title{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.07em;color:var(--tm);margin-bottom:12px;display:flex;align-items:center;gap:6px}
.section-title::after{content:'';flex:1;height:1px;background:var(--border)}

/* Right panel */
.dash-right{width:300px;min-width:300px;border-left:1px solid var(--border);background:var(--card);display:flex;flex-direction:column;flex-shrink:0}
.right-head{padding:14px 16px;border-bottom:1px solid var(--border)}
.right-head-top{display:flex;align-items:center;gap:10px;margin-bottom:2px}
.right-avatar{width:32px;height:32px;background:linear-gradient(135deg,var(--purple),var(--accent));border-radius:50%;display:flex;align-items:center;justify-content:center;color:#fff;font-size:13px;flex-shrink:0}
.right-title{font-size:13px;font-weight:700}
.right-sub{font-size:11px;color:var(--ts)}
.right-chips{padding:10px 12px;border-bottom:1px solid var(--border);display:flex;flex-direction:column;gap:5px}
.right-chip{background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:7px 10px;font-size:12px;cursor:pointer;transition:all .12s;color:var(--ts);display:flex;align-items:center;gap:6px}
.right-chip:hover{border-color:var(--purple);color:var(--purple);background:var(--pl)}
.right-chip i{font-size:11px;opacity:.7}
.right-msgs{flex:1;overflow-y:auto;padding:10px 12px;display:flex;flex-direction:column;gap:8px}
.right-msg{font-size:12.5px;line-height:1.6;padding:9px 11px;border-radius:8px;max-width:100%}
.right-msg.user{background:var(--purple);color:#fff;align-self:flex-end;max-width:90%}
.right-msg.assistant{background:var(--bg);border:1px solid var(--border)}
.right-input-wrap{padding:10px 12px;border-top:1px solid var(--border);display:flex;gap:7px}
.right-input{flex:1;border:1.5px solid var(--border);border-radius:8px;padding:7px 10px;font-size:12.5px;outline:none;background:var(--bg)}
.right-input:focus{border-color:var(--purple)}
.right-send{width:32px;height:32px;background:linear-gradient(135deg,var(--purple),var(--accent));border:none;border-radius:8px;color:#fff;cursor:pointer;display:flex;align-items:center;justify-content:center;font-size:12px;flex-shrink:0}

/* toast */
#toast{position:fixed;bottom:22px;right:22px;background:#1a1d23;color:#fff;padding:9px 16px;border-radius:10px;font-size:13px;z-index:9999;transform:translateY(60px);opacity:0;transition:all .3s;display:flex;align-items:center;gap:8px;pointer-events:none}
#toast.show{transform:translateY(0);opacity:1}
#toast.error i{color:#ef4444}
#toast.success i{color:#10b981}
</style>
</head>
<body>

<!-- Top Nav -->
<nav class="top-nav">
  <a class="nav-brand" href="/" target="_blank">
    <div class="nav-brand-ico"><i class="fas fa-brain"></i></div>
    <span class="nav-brand-txt">RAG 知识库</span>
  </a>
  <div class="nav-right">
    <button class="btn-sm" onclick="resetToUpload()" id="btn-reset" style="display:none">
      <i class="fas fa-plus"></i>新建 Dashboard
    </button>
    <button class="btn-sm primary" onclick="exportDashboard()" id="btn-export" style="display:none">
      <i class="fas fa-download"></i>导出
    </button>
  </div>
</nav>

<!-- Phase 1: Upload -->
<div id="phase-upload">
  <div class="upload-center">
    <div class="upload-hero">
      <div class="upload-hero-ico"><i class="fas fa-magic"></i></div>
      <h1>生成智能 Dashboard</h1>
      <p>上传文档，AI 自动解析内容并生成结构化数据仪表盘</p>
    </div>

    <!-- Dashboard type -->
    <div class="type-select">
      <div class="type-card sel" data-type="auto" onclick="selectType(this,'auto')">
        <div class="tc-ico">🤖</div>
        <div class="tc-t">智能识别</div>
        <div class="tc-s">自动判断最佳结构</div>
      </div>
      <div class="type-card" data-type="credit" onclick="selectType(this,'credit')">
        <div class="tc-ico">💳</div>
        <div class="tc-t">信贷报告</div>
        <div class="tc-s">融资条款 · 风险分析</div>
      </div>
      <div class="type-card" data-type="report" onclick="selectType(this,'report')">
        <div class="tc-ico">📊</div>
        <div class="tc-t">数据报告</div>
        <div class="tc-s">核心数据 · 趋势分析</div>
      </div>
      <div class="type-card" data-type="general" onclick="selectType(this,'general')">
        <div class="tc-ico">📋</div>
        <div class="tc-t">通用摘要</div>
        <div class="tc-s">概览要点 · 关键信息</div>
      </div>
    </div>

    <!-- Drop zone -->
    <div class="drop-zone" id="drop-zone"
      ondragover="event.preventDefault();this.classList.add('drag')"
      ondragleave="this.classList.remove('drag')"
      ondrop="handleDrop(event)">
      <input type="file" id="file-input" multiple
        accept=".pdf,.doc,.docx,.xls,.xlsx,.csv,.txt,.md,.png,.jpg,.jpeg,.gif,.webp"
        onchange="handleFilesSelected(event)"/>
      <div class="drop-ico"><i class="fas fa-cloud-upload-alt"></i></div>
      <div class="drop-t">拖拽文件到此处，或点击上传</div>
      <div class="drop-s">支持多文件同时上传</div>
      <div class="drop-formats">
        <span class="fmt-tag">PDF</span>
        <span class="fmt-tag">Word</span>
        <span class="fmt-tag">Excel</span>
        <span class="fmt-tag">CSV</span>
        <span class="fmt-tag">TXT</span>
        <span class="fmt-tag">图片</span>
      </div>
    </div>

    <!-- File list -->
    <div class="file-list" id="file-list"></div>

    <!-- Generate button -->
    <button class="upload-btn" id="gen-btn" onclick="startGenerate()" disabled>
      <i class="fas fa-magic"></i>
      <span id="gen-btn-txt">请先上传文件</span>
    </button>
  </div>
</div>

<!-- Phase 2: Generating -->
<div id="phase-generating" style="display:none;min-height:calc(100vh - 56px);align-items:center;justify-content:center;padding:40px 20px">
  <div class="gen-card">
    <div class="gen-spinner-wrap">
      <div class="gen-spinner"></div>
      <div class="gen-spinner-inner"><i class="fas fa-magic"></i></div>
    </div>
    <div class="gen-title">正在生成 Dashboard</div>
    <div class="gen-status" id="gen-status">准备中...</div>
    <div class="gen-steps" id="gen-steps">
      <div class="gen-step" id="gstep-1">
        <div class="step-icon"><i class="fas fa-upload"></i></div>
        <div class="gen-step-txt">
          <div class="gen-step-lbl">解析上传文件</div>
          <div class="gen-step-sub" id="gstep-1-sub">等待开始</div>
        </div>
      </div>
      <div class="gen-step" id="gstep-2">
        <div class="step-icon"><i class="fas fa-database"></i></div>
        <div class="gen-step-txt">
          <div class="gen-step-lbl">提取关键信息</div>
          <div class="gen-step-sub" id="gstep-2-sub">等待开始</div>
        </div>
      </div>
      <div class="gen-step" id="gstep-3">
        <div class="step-icon"><i class="fas fa-sitemap"></i></div>
        <div class="gen-step-txt">
          <div class="gen-step-lbl">结构化数据处理</div>
          <div class="gen-step-sub" id="gstep-3-sub">等待开始</div>
        </div>
      </div>
      <div class="gen-step" id="gstep-4">
        <div class="step-icon"><i class="fas fa-brain"></i></div>
        <div class="gen-step-txt">
          <div class="gen-step-lbl">AI 生成可视化布局</div>
          <div class="gen-step-sub" id="gstep-4-sub">等待开始</div>
        </div>
      </div>
      <div class="gen-step" id="gstep-5">
        <div class="step-icon"><i class="fas fa-paint-brush"></i></div>
        <div class="gen-step-txt">
          <div class="gen-step-lbl">渲染 Dashboard</div>
          <div class="gen-step-sub" id="gstep-5-sub">等待开始</div>
        </div>
      </div>
    </div>
    <div class="gen-prog-wrap">
      <div class="gen-prog-bar-bg">
        <div class="gen-prog-bar" id="gen-prog-bar"></div>
      </div>
      <div class="gen-pct" id="gen-pct">0%</div>
    </div>
  </div>
</div>

<!-- Phase 3: Dashboard -->
<div id="phase-dashboard" style="display:none;flex-direction:column;min-height:calc(100vh - 56px)">
  <!-- Header -->
  <div class="dash-header">
    <div class="dash-header-inner">
      <div>
        <div class="dash-doc-title" id="dash-doc-title">Dashboard</div>
        <div class="dash-doc-sub" id="dash-doc-sub"></div>
        <div class="dash-tags" id="dash-tags"></div>
      </div>
      <div class="dash-actions">
        <button class="btn-sm" onclick="resetToUpload()"><i class="fas fa-plus"></i>新建</button>
        <button class="btn-sm primary" onclick="exportDashboard()"><i class="fas fa-download"></i>导出</button>
      </div>
    </div>
    <!-- Subnav tabs -->
    <div class="dash-subnav" id="dash-subnav"></div>
  </div>

  <!-- Body -->
  <div class="dash-body">
    <!-- Left nav -->
    <div class="dash-leftnav" id="dash-leftnav">
      <div class="leftnav-sec">内容导航</div>
    </div>

    <!-- Main -->
    <div class="dash-main" id="dash-main"></div>

    <!-- Right AI panel -->
    <div class="dash-right">
      <div class="right-head">
        <div class="right-head-top">
          <div class="right-avatar"><i class="fas fa-robot"></i></div>
          <div>
            <div class="right-title">AI 分析助手</div>
            <div class="right-sub">基于当前文档实时问答</div>
          </div>
        </div>
      </div>
      <div class="right-chips" id="right-chips"></div>
      <div class="right-msgs" id="right-msgs">
        <div class="right-msg assistant">
          <i class="fas fa-robot" style="color:var(--purple);margin-right:5px"></i>
          Dashboard 已生成！您可以点击上方快捷问题，或直接向我提问关于文档内容的问题。
        </div>
      </div>
      <div class="right-input-wrap">
        <input class="right-input" id="right-input" placeholder="输入问题..." onkeydown="if(event.key==='Enter')sendRightMsg()"/>
        <button class="right-send" onclick="sendRightMsg()"><i class="fas fa-paper-plane"></i></button>
      </div>
    </div>
  </div>
</div>

<div id="toast"><i class="fas fa-check-circle"></i><span id="toast-msg"></span></div>

<script>
// ── State ──────────────────────────────────────────────
let uploadedFiles = []
let selectedType = 'auto'
let dashData = null
let currentDocIds = []
let rightChatHistory = []

// ── Toast ──────────────────────────────────────────────
function showToast(msg, type='success') {
  const t = document.getElementById('toast')
  const m = document.getElementById('toast-msg')
  t.className = type
  m.textContent = msg
  t.classList.add('show')
  setTimeout(() => t.classList.remove('show'), 2800)
}

// ── Type select ────────────────────────────────────────
function selectType(el, type) {
  document.querySelectorAll('.type-card').forEach(c => c.classList.remove('sel'))
  el.classList.add('sel')
  selectedType = type
}

// ── File handling ──────────────────────────────────────
const FILE_ICONS = {
  pdf:  {ico:'fa-file-pdf',   bg:'#fef2f2', col:'#ef4444'},
  doc:  {ico:'fa-file-word',  bg:'#eff6ff', col:'#2563eb'},
  docx: {ico:'fa-file-word',  bg:'#eff6ff', col:'#2563eb'},
  xls:  {ico:'fa-file-excel', bg:'#ecfdf5', col:'#10b981'},
  xlsx: {ico:'fa-file-excel', bg:'#ecfdf5', col:'#10b981'},
  csv:  {ico:'fa-file-csv',   bg:'#ecfdf5', col:'#059669'},
  txt:  {ico:'fa-file-alt',   bg:'#f5f3ff', col:'#8b5cf6'},
  md:   {ico:'fa-file-code',  bg:'#f5f3ff', col:'#8b5cf6'},
  png:  {ico:'fa-file-image', bg:'#fffbeb', col:'#f59e0b'},
  jpg:  {ico:'fa-file-image', bg:'#fffbeb', col:'#f59e0b'},
  jpeg: {ico:'fa-file-image', bg:'#fffbeb', col:'#f59e0b'},
  gif:  {ico:'fa-file-image', bg:'#fffbeb', col:'#f59e0b'},
  webp: {ico:'fa-file-image', bg:'#fffbeb', col:'#f59e0b'},
}
function getFI(name) {
  const ext = (name.split('.').pop()||'').toLowerCase()
  return FILE_ICONS[ext] || {ico:'fa-file', bg:'#f7f8fa', col:'#6b7280'}
}
function fmtSize(bytes) {
  if (bytes < 1024) return bytes + ' B'
  if (bytes < 1048576) return (bytes/1024).toFixed(1) + ' KB'
  return (bytes/1048576).toFixed(1) + ' MB'
}
function getCategory(name) {
  const ext = (name.split('.').pop()||'').toLowerCase()
  if (['pdf'].includes(ext)) return '产品文档'
  if (['doc','docx'].includes(ext)) return '产品文档'
  if (['xls','xlsx','csv'].includes(ext)) return '数据表格'
  if (['png','jpg','jpeg','gif','webp'].includes(ext)) return '图片资料'
  return '通用文档'
}

function handleDrop(e) {
  e.preventDefault()
  document.getElementById('drop-zone').classList.remove('drag')
  addFiles(Array.from(e.dataTransfer.files))
}
function handleFilesSelected(e) {
  addFiles(Array.from(e.target.files))
  e.target.value = ''
}
function addFiles(files) {
  files.forEach(f => {
    if (!uploadedFiles.find(x => x.name === f.name)) uploadedFiles.push(f)
  })
  renderFileList()
}
function removeFile(i) {
  uploadedFiles.splice(i,1)
  renderFileList()
}
function renderFileList() {
  const list = document.getElementById('file-list')
  const btn = document.getElementById('gen-btn')
  const btnTxt = document.getElementById('gen-btn-txt')
  if (!uploadedFiles.length) {
    list.innerHTML = ''
    btn.disabled = true
    btnTxt.textContent = '请先上传文件'
    return
  }
  list.innerHTML = uploadedFiles.map((f,i) => {
    const fi = getFI(f.name)
    return \`<div class="file-item">
      <div class="file-item-ico" style="background:\${fi.bg}"><i class="fas \${fi.ico}" style="color:\${fi.col}"></i></div>
      <div class="file-item-name">\${f.name}</div>
      <div class="file-item-sz">\${fmtSize(f.size)}</div>
      <button class="file-item-del" onclick="removeFile(\${i})"><i class="fas fa-times"></i></button>
    </div>\`
  }).join('')
  btn.disabled = false
  btnTxt.textContent = \`生成 Dashboard（\${uploadedFiles.length} 个文件）\`
}

// ── Phase switching ────────────────────────────────────
function showPhase(phase) {
  document.getElementById('phase-upload').style.display = phase==='upload' ? 'flex' : 'none'
  document.getElementById('phase-generating').style.display = phase==='generating' ? 'flex' : 'none'
  document.getElementById('phase-dashboard').style.display = phase==='dashboard' ? 'flex' : 'none'
  document.getElementById('btn-reset').style.display = (phase==='dashboard'||phase==='generating') ? '' : 'none'
  document.getElementById('btn-export').style.display = phase==='dashboard' ? '' : 'none'
}
function resetToUpload() {
  uploadedFiles = []
  currentDocIds = []
  dashData = null
  renderFileList()
  // reset steps
  for(let i=1;i<=5;i++) {
    const s = document.getElementById('gstep-'+i)
    if(s) { s.className='gen-step'; s.querySelector('.gen-step-sub').textContent='等待开始' }
  }
  document.getElementById('gen-prog-bar').style.width = '0%'
  document.getElementById('gen-pct').textContent = '0%'
  showPhase('upload')
}

// ── Progress helpers ───────────────────────────────────
function setStep(n, state, sub) {
  const el = document.getElementById('gstep-'+n)
  if (!el) return
  el.className = 'gen-step' + (state ? ' '+state : '')
  if (sub !== undefined) el.querySelector('.gen-step-sub').textContent = sub
  if (state==='active') document.getElementById('gen-status').textContent = el.querySelector('.gen-step-lbl').textContent + '...'
  if (state==='done') el.querySelector('.gen-step-sub').textContent = '✓ 完成'
}
function setProgress(pct) {
  document.getElementById('gen-prog-bar').style.width = pct + '%'
  document.getElementById('gen-pct').textContent = pct + '%'
}
function sleep(ms) { return new Promise(r => setTimeout(r, ms)) }

// ── File reading ───────────────────────────────────────
async function readFileText(file) {
  const ext = (file.name.split('.').pop()||'').toLowerCase()
  if (['png','jpg','jpeg','gif','webp','bmp'].includes(ext)) {
    return new Promise((res,rej) => {
      const reader = new FileReader()
      reader.onload = async e => {
        try {
          const r = await fetch('/api/vision', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image:e.target.result,fileName:file.name})})
          const d = await r.json()
          res(d.text || '[图片内容]')
        } catch(err) { res('[图片: '+file.name+']') }
      }
      reader.readAsDataURL(file)
    })
  }
  if (['pdf','doc','docx','xls','xlsx'].includes(ext)) {
    return new Promise((res) => {
      const reader = new FileReader()
      reader.onload = async e => {
        try {
          const b64 = e.target.result.split(',')[1]
          const r = await fetch('/api/parse-file', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({fileName:file.name,fileType:ext,data:b64})})
          const d = await r.json()
          res(d.text || '[文件: '+file.name+']')
        } catch(err) { res('[文件: '+file.name+']') }
      }
      reader.readAsDataURL(file)
    })
  }
  return new Promise((res,rej) => {
    const reader = new FileReader()
    reader.onload = e => res(e.target.result)
    reader.onerror = () => res('[读取失败: '+file.name+']')
    reader.readAsText(file, 'UTF-8')
  })
}

// ── Main generate flow ─────────────────────────────────
async function startGenerate() {
  if (!uploadedFiles.length) return
  showPhase('generating')

  try {
    // Step 1: Parse & upload files
    setStep(1, 'active', '正在解析文件...')
    setProgress(5)
    const docIds = []
    for (let i = 0; i < uploadedFiles.length; i++) {
      const file = uploadedFiles[i]
      setStep(1, 'active', \`解析中 (\${i+1}/\${uploadedFiles.length}): \${file.name}\`)
      const text = await readFileText(file)
      const res = await fetch('/api/documents', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({name:file.name, content:text, category:getCategory(file.name), fileType:(file.name.split('.').pop()||'').toLowerCase()})
      })
      const data = await res.json()
      if (data.id) docIds.push(data.id)
      setProgress(5 + Math.round(15 * (i+1) / uploadedFiles.length))
    }
    if (!docIds.length) throw new Error('文件上传失败')
    setStep(1, 'done')
    currentDocIds = docIds
    setProgress(20)

    // Step 2: Extract info
    setStep(2, 'active', '正在分析文档结构...')
    await sleep(500)
    setStep(2, 'done')
    setProgress(40)

    // Step 3: Structure
    setStep(3, 'active', '正在结构化处理...')
    await sleep(400)
    setStep(3, 'done')
    setProgress(55)

    // Step 4: AI generate
    setStep(4, 'active', '调用 AI 生成仪表盘数据...')
    const dashJson = await callDashAPI(docIds, selectedType, (token) => {
      // Show token count progress hint
    })
    setStep(4, 'done')
    setProgress(88)

    // Step 5: Render
    setStep(5, 'active', '渲染 Dashboard...')
    await sleep(300)

    let parsed = null
    try {
      const m = dashJson.match(/\\{[\\s\\S]*\\}/)
      if (m) parsed = JSON.parse(m[0])
    } catch(e) { console.error('parse err', e) }
    if (!parsed || !parsed.sections) {
      parsed = buildFallback(docIds)
    }
    dashData = parsed
    setStep(5, 'done')
    setProgress(100)
    await sleep(600)
    renderDashboard(dashData)
    showPhase('dashboard')

  } catch(e) {
    console.error(e)
    showToast('生成失败: ' + e.message, 'error')
    showPhase('upload')
  }
}

// ── Call /api/dashboard SSE ────────────────────────────
async function callDashAPI(docIds, dashType, onToken) {
  return new Promise(async (resolve) => {
    try {
      const res = await fetch('/api/dashboard', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({docIds, dashType: dashType || 'auto'})
      })
      let fullText = ''
      const reader = res.body.getReader()
      const dec = new TextDecoder()
      while (true) {
        const {done, value} = await reader.read()
        if (done) break
        for (const line of dec.decode(value).split('\\n').filter(l => l.startsWith('data:'))) {
          const p = line.slice(5).trim()
          if (p === '[DONE]') continue
          try {
            const d = JSON.parse(p)
            if (d.type === 'token') { fullText += d.token; if(onToken) onToken(d.token) }
            if (d.type === 'done' && d.fullText) fullText = d.fullText
          } catch {}
        }
      }
      resolve(fullText)
    } catch(e) { resolve('') }
  })
}

// ── Fallback dashboard ─────────────────────────────────
async function buildFallback(docIds) {
  const docs = []
  for (const id of docIds) {
    try { docs.push(await (await fetch('/api/documents/'+id)).json()) } catch {}
  }
  const main = docs[0] || {}
  return {
    title: main.name || 'Dashboard',
    subtitle: '基于 '+docs.length+' 份文档',
    tags: [...new Set(docs.map(d=>d.category||'通用'))],
    sections: [{
      id:'overview', label:'概览', icon:'fa-home',
      blocks:[
        {type:'hero_band', title:main.name||'文档概览', subtitle:main.category||'', tags:docs.map(d=>d.name||'').slice(0,4), kpis:docs.slice(0,4).map(d=>({value:String(d.chunkCount||0), label:d.name?.slice(0,12)||'文档', sub:d.category||'', status:'ok'}))},
        {type:'kv_grid', title:'文档信息', items:docs.flatMap(d=>[{k:'文档名',v:d.name||'—'},{k:'分类',v:d.category||'通用'},{k:'片段数',v:String(d.chunkCount||0)},{k:'大小',v:fmtSize(d.size||0)}]).slice(0,8)}
      ]
    }],
    ai_chips: ['总结核心内容', '列出关键信息', '分析文档结构', '提取重要数据']
  }
}

// ── Render Dashboard ───────────────────────────────────
function renderDashboard(data) {
  if (!data) return
  document.getElementById('dash-doc-title').textContent = data.title || 'Dashboard'
  document.getElementById('dash-doc-sub').textContent = data.subtitle || ''
  // Tags
  const tagsEl = document.getElementById('dash-tags')
  tagsEl.innerHTML = (data.tags||[]).map(t => \`<span class="dash-tag">\${t}</span>\`).join('')

  // Build subnav + leftnav + sections
  const subnav = document.getElementById('dash-subnav')
  const leftnav = document.getElementById('dash-leftnav')
  const main = document.getElementById('dash-main')
  subnav.innerHTML = ''
  leftnav.innerHTML = '<div class="leftnav-sec">内容导航</div>'
  main.innerHTML = ''

  const sections = data.sections || []
  sections.forEach((sec, idx) => {
    // Subnav tab
    const tab = document.createElement('div')
    tab.className = 'dash-tab' + (idx===0?' active':'')
    tab.dataset.idx = idx
    tab.innerHTML = \`<i class="fas \${sec.icon||'fa-circle'}" style="font-size:12px"></i>\${sec.label||'板块'+(idx+1)}\`
    tab.onclick = () => switchSection(idx)
    subnav.appendChild(tab)

    // Left nav item
    const navItem = document.createElement('div')
    navItem.className = 'leftnav-item' + (idx===0?' active':'')
    navItem.dataset.idx = idx
    navItem.innerHTML = \`<i class="fas \${sec.icon||'fa-circle'}"></i>\${sec.label||'板块'+(idx+1)}\`
    navItem.onclick = () => switchSection(idx)
    leftnav.appendChild(navItem)

    // Section content
    const wrap = document.createElement('div')
    wrap.className = 'dash-section-wrap' + (idx===0?' active':'')
    wrap.id = 'dsec-'+idx
    wrap.innerHTML = renderBlocks(sec.blocks || [])
    main.appendChild(wrap)
  })

  // AI chips
  const chips = document.getElementById('right-chips')
  chips.innerHTML = (data.ai_chips || []).map(c =>
    \`<div class="right-chip" onclick="askChip('\${c.replace(/'/g,"\\\\'")}')"><i class="fas fa-bolt"></i>\${c}</div>\`
  ).join('')
}

function switchSection(idx) {
  document.querySelectorAll('.dash-tab').forEach((t,i) => t.classList.toggle('active', i===idx))
  document.querySelectorAll('.leftnav-item').forEach((t,i) => t.classList.toggle('active', i===idx))
  document.querySelectorAll('.dash-section-wrap').forEach((w,i) => w.classList.toggle('active', i===idx))
}

function renderBlocks(blocks) {
  return blocks.map(b => {
    switch(b.type) {
      case 'hero_band': return renderHeroBand(b)
      case 'cards_row': return renderCardsRow(b)
      case 'kv_grid':  return renderKvGrid(b)
      case 'table':    return renderTable(b)
      case 'risk_list':return renderRiskList(b)
      case 'timeline': return renderTimeline(b)
      default: return ''
    }
  }).join('')
}

function renderHeroBand(b) {
  const kpis = (b.kpis||[]).map(k => {
    const st = k.status==='ok'?'kpi-ok':k.status==='warn'?'kpi-warn':k.status==='bad'?'kpi-bad':''
    return \`<div class="hero-kpi">
      <div class="hero-kpi-l">\${k.label||''}</div>
      <div class="hero-kpi-v">\${k.value||'—'}</div>
      <div class="hero-kpi-sub">\${k.sub||''}</div>
      \${st ? \`<div class="kpi-badge \${st}">\${k.status==='ok'?'✓ 正常':k.status==='warn'?'⚠ 注意':'✗ 风险'}</div>\` : ''}
    </div>\`
  }).join('')
  const tags = (b.tags||[]).map(t=>\`<span class="hero-badge">\${t}</span>\`).join('')
  return \`<div class="hero-band">
    <h2>\${b.title||''}</h2>
    <div class="hero-meta">\${tags}\${b.subtitle?\`<span>\${b.subtitle}</span>\`:''}</div>
    \${kpis?\`<div class="hero-kpis">\${kpis}</div>\`:''}
  </div>\`
}

function renderCardsRow(b) {
  const cards = (b.items||[]).map(it => {
    const tClass = it.trendType==='up'?'trend-up':it.trendType==='dn'?'trend-dn':'trend-nt'
    return \`<div class="metric-card">
      <div class="metric-ico" style="background:\${it.bg||'#f3f4f6'}">\${it.ico||''}</div>
      <div class="metric-val" style="color:\${it.color||'var(--tp)'}">\${it.value||'—'}</div>
      <div class="metric-lbl">\${it.label||''}</div>
      \${it.trend?\`<div class="metric-trend \${tClass}">\${it.trend}</div>\`:''}
    </div>\`
  }).join('')
  return \`<div class="cards-row">\${cards}</div>\`
}

function renderKvGrid(b) {
  const items = (b.items||[]).map(it =>
    \`<div class="kv-item"><div class="kv-k">\${it.k||''}</div><div class="kv-v">\${it.v||'—'}</div></div>\`
  ).join('')
  const title = b.title ? \`<div class="section-title"><i class="fas fa-list" style="color:var(--tm)"></i>\${b.title}</div>\` : ''
  return title + \`<div class="kv-grid">\${items}</div>\`
}

function renderTable(b) {
  const hdrs = (b.cols||[]).map(c=>\`<th>\${c}</th>\`).join('')
  const rows = (b.rows||[]).map(r=>\`<tr>\${r.map(c=>\`<td>\${c}</td>\`).join('')}</tr>\`).join('')
  const badge = b.badge ? \`<span class="t-badge" style="background:\${b.badgeColor||'#eff6ff'};color:\${b.badgeTextColor||'#2563eb'}">\${b.badge}</span>\` : ''
  return \`<div class="table-card">
    <div class="table-head">
      <span class="table-head-t">\${b.title||''}</span>\${badge}
    </div>
    <div style="overflow-x:auto"><table class="data-table"><thead><tr>\${hdrs}</tr></thead><tbody>\${rows}</tbody></table></div>
  </div>\`
}

function renderRiskList(b) {
  const items = (b.items||[]).map(it => {
    const dc = it.level==='hi'?'risk-hi':it.level==='md'?'risk-md':'risk-lo'
    return \`<div class="risk-item">
      <div class="risk-dot \${dc}"></div>
      <div><div class="risk-body-t">\${it.title||''}</div><div class="risk-body-s">\${it.desc||''}</div></div>
    </div>\`
  }).join('')
  const title = b.title ? \`<div class="section-title"><i class="fas fa-exclamation-triangle" style="color:var(--orange)"></i>\${b.title}</div>\` : ''
  return title + \`<div class="risk-list">\${items}</div>\`
}

function renderTimeline(b) {
  const items = (b.items||[]).map(it =>
    \`<div class="tl-item">
      <div class="tl-dot" style="background:\${it.color||'var(--accent)'}"></div>
      <div class="tl-date">\${it.date||''}</div>
      <div><div class="tl-t">\${it.title||''}</div><div class="tl-s">\${it.desc||''}</div></div>
    </div>\`
  ).join('')
  const title = b.title ? \`<div class="section-title"><i class="fas fa-clock" style="color:var(--accent)"></i>\${b.title}</div>\` : ''
  return title + \`<div class="timeline">\${items}</div>\`
}

// ── Right panel chat ───────────────────────────────────
async function askChip(q) {
  await sendChatMsg(q)
}
async function sendRightMsg() {
  const input = document.getElementById('right-input')
  const q = input.value.trim()
  if (!q) return
  input.value = ''
  await sendChatMsg(q)
}
async function sendChatMsg(q) {
  const msgs = document.getElementById('right-msgs')
  // User message
  const userDiv = document.createElement('div')
  userDiv.className = 'right-msg user'
  userDiv.textContent = q
  msgs.appendChild(userDiv)
  msgs.scrollTop = msgs.scrollHeight

  // Assistant placeholder
  const assistDiv = document.createElement('div')
  assistDiv.className = 'right-msg assistant'
  assistDiv.innerHTML = '<span style="color:var(--tm)">思考中...</span>'
  msgs.appendChild(assistDiv)
  msgs.scrollTop = msgs.scrollHeight

  try {
    const res = await fetch('/api/chat', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({question: q})
    })
    let answer = ''
    const reader = res.body.getReader()
    const dec = new TextDecoder()
    while(true) {
      const {done, value} = await reader.read()
      if(done) break
      for(const line of dec.decode(value).split('\\n').filter(l=>l.startsWith('data:'))) {
        const p = line.slice(5).trim()
        if(p==='[DONE]') continue
        try {
          const d = JSON.parse(p)
          if(d.type==='token') {
            answer += d.token
            assistDiv.innerHTML = (typeof marked !== 'undefined' && marked.parse) ? marked.parse(answer) : answer
            msgs.scrollTop = msgs.scrollHeight
          }
        } catch {}
      }
    }
    if(!answer) assistDiv.innerHTML = '<span style="color:var(--ts)">暂无回答</span>'
  } catch(e) {
    assistDiv.innerHTML = '<span style="color:var(--red)">请求失败: '+e.message+'</span>'
  }
}

function exportDashboard() {
  if (!dashData) { showToast('暂无 Dashboard 数据', 'error'); return }
  const blob = new Blob([JSON.stringify(dashData, null, 2)], {type:'application/json'})
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url; a.download = 'dashboard.json'; a.click()
  URL.revokeObjectURL(url)
  showToast('已导出 dashboard.json')
}

// ── Init ───────────────────────────────────────────────
showPhase('upload')
</script>
</body>
</html>`)
})

// ── Frontend ──────────────────────────────────────────────────────────────────
app.get('*', (c) => {
  return c.html(`<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>RAG 知识库问答系统</title>
<link href="https://cdn.jsdelivr.net/npm/@fortawesome/fontawesome-free@6.4.0/css/all.min.css" rel="stylesheet"/>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<style>
:root{
  --bg:#f7f8fa;--sb:#fff;--card:#fff;--border:#e8eaed;
  --tp:#1a1d23;--ts:#6b7280;--tm:#9ca3af;
  --accent:#2563eb;--al:#eff6ff;--ah:#1d4ed8;
  --green:#10b981;--gl:#ecfdf5;
  --orange:#f59e0b;--ol:#fffbeb;
  --red:#ef4444;--rl:#fef2f2;
  --purple:#8b5cf6;--pl:#f5f3ff;
  --sb-w:260px;
}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,sans-serif;background:var(--bg);color:var(--tp);height:100vh;display:flex;overflow:hidden;font-size:14px}

/* ══ SIDEBAR ══ */
#sidebar{width:var(--sb-w);min-width:var(--sb-w);flex-shrink:0;background:var(--sb);border-right:1px solid var(--border);display:flex;flex-direction:column;height:100vh;overflow:hidden}
.sb-head{padding:18px 16px 14px;border-bottom:1px solid var(--border);flex-shrink:0}
.sb-logo{display:flex;align-items:center;gap:10px;margin-bottom:3px}
.sb-logo-ico{width:30px;height:30px;background:var(--accent);border-radius:8px;display:flex;align-items:center;justify-content:center;color:#fff;font-size:13px;flex-shrink:0}
.sb-logo-txt{font-size:14px;font-weight:700}
.sb-logo-sub{font-size:10px;color:var(--tm);margin-left:40px}
/* stats strip */
.sb-stats{display:grid;grid-template-columns:1fr 1fr;gap:6px;padding:10px 12px;border-bottom:1px solid var(--border);flex-shrink:0}
.sb-stat{background:var(--bg);border-radius:8px;padding:9px 10px}
.sb-stat-v{font-size:18px;font-weight:700;line-height:1.1}
.sb-stat-l{font-size:10px;color:var(--tm);text-transform:uppercase;letter-spacing:.04em;margin-top:1px}
.sb-stat-b{font-size:10px;font-weight:600;margin-top:2px}
/* nav */
.sb-nav{flex:1;overflow-y:auto;padding:8px 0 0}
.sb-sec{padding:6px 14px 3px;font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.08em;color:var(--tm)}
.nav-item{display:flex;align-items:center;justify-content:space-between;padding:8px 12px;margin:1px 8px;border-radius:8px;cursor:pointer;transition:background .12s;user-select:none}
.nav-item:hover{background:var(--bg)}
.nav-item.active{background:var(--al)}
.nav-l{display:flex;align-items:center;gap:9px;min-width:0}
.nav-ico{width:26px;height:26px;border-radius:7px;display:flex;align-items:center;justify-content:center;font-size:12px;flex-shrink:0}
.nav-txt{min-width:0}
.nav-lbl{font-size:13px;font-weight:500;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.nav-sub{font-size:10px;color:var(--tm);margin-top:1px}
.nav-bdg{font-size:10px;font-weight:700;padding:2px 7px;border-radius:20px;flex-shrink:0}
.nb-blue{background:var(--al);color:var(--accent)}
.nb-green{background:var(--gl);color:var(--green)}
.nb-orange{background:var(--ol);color:var(--orange)}
.nb-new{background:var(--accent);color:#fff}
/* history in sidebar */
.hist-list{margin:0 8px 0;border-radius:8px;overflow:hidden;background:var(--bg);border:1px solid var(--border)}
.hist-item{padding:9px 12px;cursor:pointer;border-bottom:1px solid var(--border);transition:background .12s;position:relative}
.hist-item:last-child{border-bottom:none}
.hist-item:hover{background:#f0f4ff}
.hist-item.active-sess{background:var(--al)}
.hist-item-q{font-size:12px;font-weight:500;color:var(--tp);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.hist-item-meta{font-size:10px;color:var(--tm);margin-top:3px;display:flex;gap:6px;align-items:center}
.hist-item-del{position:absolute;right:8px;top:50%;transform:translateY(-50%);width:20px;height:20px;border:none;background:none;cursor:pointer;color:var(--tm);border-radius:4px;display:none;align-items:center;justify-content:center;font-size:11px}
.hist-item:hover .hist-item-del{display:flex}
.hist-item-del:hover{background:var(--rl);color:var(--red)}
.hist-expand{padding:8px 12px;font-size:11px;color:var(--accent);cursor:pointer;text-align:center;border-top:1px solid var(--border);display:flex;align-items:center;justify-content:center;gap:5px}
.hist-expand:hover{background:var(--al)}
.hist-empty{padding:16px;text-align:center;color:var(--tm);font-size:12px}
.sb-bottom{padding:10px 12px;border-top:1px solid var(--border);flex-shrink:0}

/* ══ MAIN ══ */
#main{flex:1;display:flex;flex-direction:column;height:100vh;overflow:hidden;min-width:0}

/* ══ VIEW SYSTEM ══ */
.view{flex:1;display:flex;flex-direction:column;overflow:hidden;min-height:0}
.view.hidden{display:none!important}

/* ── CHAT VIEW ── */
#view-chat{background:var(--bg);display:flex;flex-direction:column}
/* 欢迎区：空状态居中展示 */
.welcome-wrap{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:0 24px 20px;min-height:0;overflow-y:auto;width:100%}
.welcome-wrap.has-msgs{display:none}
.welcome-hero{text-align:center;margin-bottom:20px}
.welcome-hero .hero-icon{width:60px;height:60px;background:linear-gradient(135deg,var(--accent) 0%,#7c3aed 100%);border-radius:18px;display:inline-flex;align-items:center;justify-content:center;color:#fff;font-size:24px;margin-bottom:16px;box-shadow:0 8px 28px rgba(37,99,235,.3)}
.welcome-hero h1{font-size:22px;font-weight:700;color:var(--tp);margin-bottom:6px}
.welcome-hero p{font-size:13px;color:var(--ts);line-height:1.6;max-width:560px}
.gen-banner{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:13px 18px;display:flex;align-items:center;justify-content:space-between;margin-bottom:14px;width:100%;max-width:860px}
.gen-banner-l{display:flex;align-items:center;gap:11px}
.gen-ico{width:36px;height:36px;background:var(--al);border-radius:9px;display:flex;align-items:center;justify-content:center;color:var(--accent);font-size:15px}
.gen-title{font-size:13px;font-weight:600}
.gen-sub{font-size:11px;color:var(--ts);margin-top:2px}
.qgrid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;width:100%;max-width:860px;align-items:stretch}
.qcard{background:var(--card);border:1px solid var(--border);border-radius:11px;padding:16px 16px 14px;cursor:pointer;transition:all .15s;display:flex;flex-direction:column;align-items:flex-start;height:100%}
.qcard:hover{border-color:var(--accent);box-shadow:0 3px 12px rgba(37,99,235,.1);transform:translateY(-1px)}
.qcard-ico{font-size:20px;margin-bottom:8px}
.qcard-t{font-size:12.5px;font-weight:600;color:var(--tp)}
.qcard-s{font-size:11px;color:var(--ts);margin-top:3px;line-height:1.4}
/* messages */
.msgs{flex:1;overflow-y:auto;padding:14px 20px 8px;display:flex;flex-direction:column;gap:14px;display:none;align-items:stretch}
.msgs-inner{width:100%;max-width:900px;margin:0 auto;display:flex;flex-direction:column;gap:14px}
.msgs.has-msgs{display:flex}
/* 聊天区有消息时的 topbar */
.chat-topbar{padding:12px 20px 10px;flex-shrink:0;border-bottom:1px solid var(--border);background:var(--card);display:none}
.chat-topbar.has-msgs{display:block}
.chat-topbar h1{font-size:16px;font-weight:700}
.chat-topbar p{font-size:12px;color:var(--ts);margin-top:2px}
.msg{display:flex;gap:10px}
.msg.user{flex-direction:row-reverse}
.msg-av{width:32px;height:32px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:12px;flex-shrink:0;margin-top:2px}
.msg.assistant .msg-av{background:var(--accent);color:#fff}
.msg.user .msg-av{background:var(--purple);color:#fff}
.msg-bbl{max-width:76%;min-width:0}
.msg.user .msg-bbl{align-items:flex-end;display:flex;flex-direction:column}
.msg-cnt{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:11px 14px;font-size:13px;line-height:1.7;color:var(--tp)}
.msg.user .msg-cnt{background:var(--accent);border-color:var(--accent);color:#fff;border-radius:12px 4px 12px 12px}
.msg.assistant .msg-cnt{border-radius:4px 12px 12px 12px}
.msg-cnt p{margin-bottom:5px}.msg-cnt p:last-child{margin-bottom:0}
.msg-cnt ul,.msg-cnt ol{padding-left:16px;margin:5px 0}
.msg-cnt li{margin-bottom:2px}
.msg-cnt h1,.msg-cnt h2,.msg-cnt h3{font-weight:700;margin:8px 0 4px}
.msg-cnt h1{font-size:15px}.msg-cnt h2{font-size:13.5px}.msg-cnt h3{font-size:13px}
.msg-cnt code{background:rgba(0,0,0,.06);padding:1px 5px;border-radius:4px;font-size:11.5px}
.msg-cnt pre{background:rgba(0,0,0,.04);padding:10px;border-radius:8px;overflow-x:auto;margin:5px 0}
.msg-cnt blockquote{border-left:3px solid var(--border);padding-left:10px;color:var(--ts);margin:5px 0}
.msg-cnt strong{font-weight:700}
.msg-cnt table{border-collapse:collapse;width:100%;margin:6px 0;font-size:12px}
.msg-cnt th,.msg-cnt td{border:1px solid var(--border);padding:5px 8px;text-align:left}
.msg-cnt th{background:var(--bg);font-weight:600}
.msg-srcs{display:flex;flex-wrap:wrap;gap:5px;margin-top:6px}
.src-tag{background:var(--al);color:var(--accent);font-size:11px;padding:2px 8px;border-radius:20px;font-weight:500}
.msg-time{font-size:10px;color:var(--tm);margin-top:4px;padding:0 3px}
.msg.user .msg-time{text-align:right}
.report-badge{background:var(--pl);color:var(--purple);font-size:11px;padding:2px 9px;border-radius:20px;font-weight:600;margin-bottom:5px;display:inline-flex;align-items:center;gap:4px}
.typing-dots{display:flex;gap:4px}
.typing-dots span{width:6px;height:6px;background:var(--tm);border-radius:50%;animation:tdot 1.2s infinite}
.typing-dots span:nth-child(2){animation-delay:.2s}
.typing-dots span:nth-child(3){animation-delay:.4s}
@keyframes tdot{0%,60%,100%{transform:translateY(0)}30%{transform:translateY(-5px)}}
.thinking{display:flex;align-items:center;gap:8px;color:var(--tm);font-size:12.5px}
/* report panel */
/* upload progress */
.upl-prog{background:var(--al);border-radius:8px;padding:7px 12px;font-size:12px;color:var(--accent);display:flex;align-items:center;gap:8px;margin:0 16px 6px;flex-shrink:0}
.upl-prog.hidden{display:none}
/* input area */
.input-area{padding:6px 16px 14px;flex-shrink:0}
.chip-bar{display:flex;gap:6px;margin-bottom:8px;flex-wrap:nowrap;overflow-x:auto;padding-bottom:2px;scrollbar-width:none}
.chip{background:var(--card);border:1px solid var(--border);border-radius:20px;padding:4px 11px;font-size:11.5px;color:var(--ts);cursor:pointer;transition:all .12s;display:flex;align-items:center;gap:4px;white-space:nowrap}
.chip:hover{border-color:var(--accent);color:var(--accent);background:var(--al)}
.input-wrap{background:var(--card);border:1.5px solid var(--border);border-radius:14px;transition:border-color .15s;overflow:hidden}
.input-wrap:focus-within{border-color:var(--accent);box-shadow:0 0 0 3px rgba(37,99,235,.07)}
.file-prev-bar{display:flex;flex-wrap:wrap;gap:5px;padding:9px 12px 0}
.file-prev-bar:empty{display:none}
.f-chip{display:flex;align-items:center;gap:5px;background:var(--bg);border:1px solid var(--border);border-radius:7px;padding:4px 8px;font-size:11.5px}
.f-chip-ico{font-size:12px}
.f-chip-nm{max-width:110px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.f-chip-sz{color:var(--tm);font-size:10px}
.f-chip-del{width:14px;height:14px;border:none;background:none;cursor:pointer;color:var(--tm);border-radius:3px;display:flex;align-items:center;justify-content:center;font-size:10px}
.f-chip-del:hover{background:var(--rl);color:var(--red)}
.f-chip.processing{opacity:.6}
.f-chip.done .f-chip-ico{color:var(--green)}
.f-chip.error{border-color:var(--rl)}
.input-row{display:flex;align-items:flex-end;gap:7px;padding:9px 11px}
#chat-input{flex:1;border:none;outline:none;font-size:13px;color:var(--tp);background:transparent;resize:none;font-family:inherit;min-height:20px;max-height:96px;line-height:1.5}
#chat-input::placeholder{color:var(--tm)}
.act-btns{display:flex;align-items:center;gap:5px;flex-shrink:0}
.ico-btn{width:30px;height:30px;border:1px solid var(--border);border-radius:7px;display:flex;align-items:center;justify-content:center;cursor:pointer;background:var(--bg);color:var(--ts);font-size:12px;transition:all .12s;position:relative;flex-shrink:0}
.ico-btn:hover{border-color:var(--accent);color:var(--accent);background:var(--al)}
.ico-btn input[type=file]{position:absolute;inset:0;opacity:0;cursor:pointer;width:100%;height:100%}
.send-btn{width:32px;height:32px;background:var(--accent);border:none;border-radius:8px;display:flex;align-items:center;justify-content:center;color:#fff;cursor:pointer;transition:background .12s;flex-shrink:0}
.send-btn:hover{background:var(--ah)}
.send-btn:disabled{background:var(--border);cursor:not-allowed}

/* ── KB VIEW ── */
#view-kb{background:var(--bg);display:flex;flex-direction:column}
.kb-topbar{background:var(--card);border-bottom:1px solid var(--border);padding:0 20px;flex-shrink:0}
.kb-topbar-inner{display:flex;align-items:center;justify-content:space-between;padding:14px 0 12px}
.kb-title{font-size:18px;font-weight:700}
.kb-subtitle{font-size:12px;color:var(--ts);margin-top:2px}
.kb-actions{display:flex;gap:8px;align-items:center}
/* kb stats row */
.kb-stats-row{display:flex;gap:10px;padding:12px 20px 0;flex-shrink:0}
.kb-stat-card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:12px 16px;flex:1;display:flex;align-items:center;gap:12px}
.kb-stat-ico{width:36px;height:36px;border-radius:9px;display:flex;align-items:center;justify-content:center;font-size:15px;flex-shrink:0}
.kb-stat-v{font-size:20px;font-weight:700;line-height:1}
.kb-stat-l{font-size:11px;color:var(--ts);margin-top:2px}
/* kb toolbar */
.kb-toolbar{display:flex;align-items:center;gap:10px;padding:10px 20px;flex-shrink:0}
.kb-search{flex:1;display:flex;align-items:center;gap:8px;background:var(--card);border:1.5px solid var(--border);border-radius:9px;padding:7px 12px;transition:border-color .15s}
.kb-search:focus-within{border-color:var(--accent)}
.kb-search input{flex:1;border:none;outline:none;font-size:13px;background:transparent;color:var(--tp)}
.kb-search input::placeholder{color:var(--tm)}
.kb-filter{display:flex;gap:6px}
.filter-btn{padding:6px 12px;border-radius:7px;font-size:12px;font-weight:500;cursor:pointer;border:1px solid var(--border);background:var(--card);color:var(--ts);transition:all .12s;white-space:nowrap}
.filter-btn:hover{border-color:var(--accent);color:var(--accent)}
.filter-btn.active{background:var(--accent);color:#fff;border-color:var(--accent)}
/* doc table */
.kb-body{flex:1;overflow-y:auto;padding:0 20px 20px}
.doc-table{width:100%;border-collapse:collapse;margin-top:2px}
.doc-table th{font-size:11px;font-weight:700;color:var(--tm);text-transform:uppercase;letter-spacing:.04em;padding:9px 12px;text-align:left;border-bottom:1px solid var(--border);white-space:nowrap}
.doc-table td{padding:11px 12px;border-bottom:1px solid var(--border);font-size:12.5px;vertical-align:middle}
.doc-table tr:hover td{background:rgba(37,99,235,.02)}
.doc-table tbody tr:last-child td{border-bottom:none}
.doc-ico-cell{display:flex;align-items:center;gap:10px}
.doc-ico-wrap{width:34px;height:34px;border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:15px;flex-shrink:0}
.doc-name-cell{font-weight:600;color:var(--tp);max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.doc-preview-cell{font-size:11.5px;color:var(--ts);max-width:260px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.cat-badge{padding:2px 9px;border-radius:20px;font-size:11px;font-weight:500;background:var(--al);color:var(--accent)}
.cat-badge.产品文档{background:#dbeafe;color:#1d4ed8}
.cat-badge.技术规范{background:var(--pl);color:var(--purple)}
.cat-badge.销售资料{background:var(--gl);color:var(--green)}
.cat-badge.客服知识{background:#fef9c3;color:#a16207}
.cat-badge.培训材料{background:var(--ol);color:var(--orange)}
.cat-badge.法律合规{background:var(--rl);color:var(--red)}
.cat-badge.图片资料{background:var(--pl);color:var(--purple)}
.cat-badge.数据表格{background:var(--gl);color:var(--green)}
.row-actions{display:flex;gap:4px;align-items:center}
.row-btn{width:26px;height:26px;border:none;background:transparent;cursor:pointer;border-radius:6px;display:flex;align-items:center;justify-content:center;color:var(--tm);font-size:12px;transition:all .12s}
.row-btn:hover{background:var(--bg)}
.row-btn.preview:hover{background:var(--al);color:var(--accent)}
.row-btn.del:hover{background:var(--rl);color:var(--red)}
.row-btn.ask:hover{background:var(--gl);color:var(--green)}
/* checkbox */
.doc-check{width:15px;height:15px;cursor:pointer;accent-color:var(--accent)}
.kb-bulk-bar{display:none;align-items:center;gap:10px;padding:8px 14px;background:var(--al);border-radius:8px;margin:0 20px 8px;font-size:13px;flex-shrink:0}
.kb-bulk-bar.show{display:flex}
/* doc detail panel */
.doc-detail-overlay{position:fixed;inset:0;background:rgba(0,0,0,.35);z-index:200;display:flex;align-items:flex-start;justify-content:flex-end;backdrop-filter:blur(2px)}
.doc-detail-overlay.hidden{display:none}
.doc-detail-panel{width:480px;height:100vh;background:#fff;box-shadow:-8px 0 30px rgba(0,0,0,.12);display:flex;flex-direction:column;overflow:hidden;animation:slideIn .2s ease}
@keyframes slideIn{from{transform:translateX(100%)}to{transform:translateX(0)}}
.ddp-head{padding:18px 20px 14px;border-bottom:1px solid var(--border);display:flex;align-items:flex-start;justify-content:space-between;flex-shrink:0}
.ddp-title{font-size:15px;font-weight:700;line-height:1.3;margin-right:12px}
.ddp-close{width:28px;height:28px;border:none;background:var(--bg);border-radius:7px;cursor:pointer;display:flex;align-items:center;justify-content:center;color:var(--ts);font-size:12px;flex-shrink:0}
.ddp-meta{display:flex;flex-wrap:wrap;gap:8px;padding:12px 20px;border-bottom:1px solid var(--border);flex-shrink:0}
.ddp-meta-item{display:flex;align-items:center;gap:5px;font-size:11.5px;color:var(--ts)}
.ddp-meta-item i{color:var(--tm);font-size:11px}
.ddp-body{flex:1;overflow-y:auto;padding:16px 20px}
.ddp-content{font-size:12.5px;line-height:1.7;color:var(--ts);white-space:pre-wrap;word-break:break-all}
.ddp-footer{padding:12px 20px;border-top:1px solid var(--border);display:flex;gap:8px;flex-shrink:0}
/* kb empty */
.kb-empty{text-align:center;padding:60px 20px;color:var(--tm)}
.kb-empty-ico{font-size:48px;opacity:.2;margin-bottom:14px}
/* kb upload zone inline */
.kb-upload-zone{border:2px dashed var(--border);border-radius:12px;padding:28px;text-align:center;cursor:pointer;transition:all .15s;margin:14px 20px}
.kb-upload-zone:hover,.kb-upload-zone.drag{border-color:var(--accent);background:var(--al)}
.kbuz-ico{font-size:28px;color:var(--tm);margin-bottom:8px}

/* ── Buttons ── */
.btn-primary{background:var(--accent);color:#fff;border:none;border-radius:8px;padding:7px 15px;font-size:13px;font-weight:600;cursor:pointer;transition:background .12s;white-space:nowrap;display:inline-flex;align-items:center;gap:6px}
.btn-primary:hover{background:var(--ah)}
.btn-outline{background:#fff;color:var(--tp);border:1px solid var(--border);border-radius:8px;padding:6px 13px;font-size:13px;font-weight:500;cursor:pointer;transition:all .12s;display:inline-flex;align-items:center;gap:6px;white-space:nowrap}
.btn-outline:hover{border-color:var(--accent);color:var(--accent)}
.btn-danger{background:var(--red);color:#fff;border:none;border-radius:8px;padding:6px 13px;font-size:13px;font-weight:500;cursor:pointer;display:inline-flex;align-items:center;gap:6px}
.btn-cancel{background:var(--bg);color:var(--tp);border:1px solid var(--border);border-radius:8px;padding:6px 13px;font-size:13px;cursor:pointer}

/* ── Toast ── */
#toast{position:fixed;bottom:22px;right:22px;background:#1a1d23;color:#fff;padding:9px 16px;border-radius:10px;font-size:13px;z-index:9999;transform:translateY(60px);opacity:0;transition:all .3s;display:flex;align-items:center;gap:8px;pointer-events:none}
#toast.show{transform:translateY(0);opacity:1}
#toast.success i{color:var(--green)}
#toast.error i{color:var(--red)}
#toast.info i{color:var(--orange)}

/* ── Scrollbar ── */
::-webkit-scrollbar{width:4px;height:4px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:2px}

/* ── Misc ── */
.chip-bar::-webkit-scrollbar{display:none}
.spinner{width:14px;height:14px;border:2px solid rgba(255,255,255,.3);border-top-color:#fff;border-radius:50%;animation:spin .8s linear infinite;display:inline-block}
.sp-dark{border-color:rgba(37,99,235,.2);border-top-color:var(--accent)}
@keyframes spin{to{transform:rotate(360deg)}}
.badge-dot{width:7px;height:7px;background:var(--green);border-radius:50%;display:inline-block;margin-right:4px}

/* ══ DASHBOARD VIEW ══ */
#view-dash{background:var(--bg);display:flex;flex-direction:column}
.dash-topbar{background:var(--card);border-bottom:1px solid var(--border);padding:0 20px;flex-shrink:0}
.dash-topbar-inner{display:flex;align-items:center;justify-content:space-between;padding:14px 0 12px}
.dash-title{font-size:18px;font-weight:700}
.dash-subtitle{font-size:12px;color:var(--ts);margin-top:2px}

/* Empty & generating */
.dash-empty{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:40px 20px;text-align:center}
.dash-empty-ico{font-size:52px;color:var(--border);margin-bottom:14px}
.dash-empty-t{font-size:18px;font-weight:700;color:var(--tp);margin-bottom:8px}
.dash-empty-s{font-size:13px;color:var(--ts);max-width:380px;line-height:1.6}
.dash-generating{flex:1;display:flex;align-items:center;justify-content:center;padding:40px 20px}
.dash-gen-card{background:var(--card);border:1px solid var(--border);border-radius:16px;padding:36px 40px;min-width:380px;max-width:480px;text-align:center}
.dash-gen-spinner{width:52px;height:52px;border:4px solid var(--pl);border-top-color:var(--purple);border-radius:50%;animation:spin .9s linear infinite;margin:0 auto 18px}
.dash-gen-title{font-size:17px;font-weight:700;margin-bottom:6px}
.dash-gen-sub{font-size:13px;color:var(--ts);margin-bottom:20px}
.dash-gen-steps{text-align:left;margin-bottom:20px}
.dash-step{display:flex;align-items:center;gap:10px;padding:7px 12px;border-radius:8px;font-size:13px;margin-bottom:4px;transition:all .3s}
.dash-step.active{background:var(--pl);color:var(--purple);font-weight:600}
.dash-step.done{color:var(--green)}
.dash-step.done .dstep-ico::after{content:'✓'}
.dash-step.done .dstep-ico-orig{display:none}
.dstep-ico{width:20px;text-align:center;font-size:13px}
.dash-gen-progress{height:6px;background:var(--bg);border-radius:3px;overflow:hidden;margin-bottom:6px}
.dash-gen-prog-bar{height:100%;background:linear-gradient(90deg,var(--purple),var(--accent));border-radius:3px;transition:width .4s ease}
.dash-gen-pct{font-size:12px;color:var(--ts);text-align:right}

/* Dashboard content layout */
.dash-content{flex:1;display:flex;flex-direction:column;overflow:hidden}
.dash-subnav{background:var(--card);border-bottom:1px solid var(--border);padding:0 20px;display:flex;gap:4px;flex-shrink:0}
.dash-subnav-item{padding:10px 14px;font-size:13px;font-weight:500;cursor:pointer;border-bottom:2px solid transparent;color:var(--ts);transition:all .15s;white-space:nowrap}
.dash-subnav-item.active{color:var(--purple);border-bottom-color:var(--purple)}
.dash-subnav-item:hover{color:var(--tp)}
.dash-body{flex:1;display:flex;overflow:hidden}
.dash-leftnav{width:190px;min-width:190px;background:var(--card);border-right:1px solid var(--border);overflow-y:auto;flex-shrink:0}
.dash-leftnav-sec{padding:14px 14px 6px;font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.07em;color:var(--tm)}
.dash-leftnav-item{padding:8px 14px;font-size:13px;cursor:pointer;color:var(--ts);transition:background .12s;border-left:3px solid transparent}
.dash-leftnav-item:hover{background:var(--bg);color:var(--tp)}
.dash-leftnav-item.active{background:var(--pl);color:var(--purple);border-left-color:var(--purple);font-weight:600}
.dash-main{flex:1;overflow-y:auto;padding:20px}
.dash-right{width:280px;min-width:280px;border-left:1px solid var(--border);background:var(--card);display:flex;flex-direction:column;flex-shrink:0}
.dash-right-head{padding:14px 16px;border-bottom:1px solid var(--border);display:flex;align-items:center;gap:10px}
.dash-right-avatar{width:32px;height:32px;background:var(--purple);border-radius:50%;display:flex;align-items:center;justify-content:center;color:#fff;font-size:13px;flex-shrink:0}
.dash-right-title{font-size:13px;font-weight:600}
.dash-right-sub{font-size:11px;color:var(--ts)}
.dash-right-chips{padding:10px 12px 6px;display:flex;flex-direction:column;gap:5px;border-bottom:1px solid var(--border)}
.dash-right-chip{background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:7px 10px;font-size:12px;cursor:pointer;transition:all .12s;color:var(--ts)}
.dash-right-chip:hover{border-color:var(--purple);color:var(--purple);background:var(--pl)}
.dash-right-msgs{flex:1;overflow-y:auto;padding:10px 12px;display:flex;flex-direction:column;gap:8px}
.dash-msg{font-size:12.5px;line-height:1.6;padding:8px 10px;border-radius:8px}
.dash-msg.user{background:var(--purple);color:#fff;align-self:flex-end;max-width:90%}
.dash-msg.assistant{background:var(--bg);border:1px solid var(--border);align-self:flex-start;max-width:95%}
.dash-right-input{padding:10px 12px;border-top:1px solid var(--border);display:flex;gap:6px}
.dash-right-input input{flex:1;border:1.5px solid var(--border);border-radius:8px;padding:7px 10px;font-size:12.5px;outline:none;background:var(--bg);color:var(--tp)}
.dash-right-input input:focus{border-color:var(--purple)}
.dash-right-input button{width:30px;height:30px;background:var(--purple);border:none;border-radius:7px;color:#fff;cursor:pointer;display:flex;align-items:center;justify-content:center;font-size:12px;flex-shrink:0}

/* Dashboard data cards */
.dash-section{margin-bottom:20px}
.dash-section-title{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.06em;color:var(--tm);margin-bottom:10px;display:flex;align-items:center;gap:6px}
.dash-hero-band{background:linear-gradient(135deg,#1e3a5f 0%,#0f2340 100%);border-radius:14px;padding:22px 24px;margin-bottom:16px;color:#fff}
.dash-hero-band h2{font-size:20px;font-weight:800;margin-bottom:4px}
.dash-hero-band .hero-meta{font-size:12px;color:rgba(255,255,255,.65);margin-bottom:16px;display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.hero-tag{background:rgba(255,255,255,.12);border-radius:20px;padding:3px 10px;font-size:11px;font-weight:500}
.dash-kpi-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;margin-top:12px}
.dash-kpi{background:rgba(255,255,255,.08);border-radius:10px;padding:12px 14px;border:1px solid rgba(255,255,255,.1)}
.dash-kpi-v{font-size:22px;font-weight:800;line-height:1;margin-bottom:4px}
.dash-kpi-l{font-size:11px;color:rgba(255,255,255,.6);margin-bottom:6px}
.dash-kpi-sub{font-size:11px;color:rgba(255,255,255,.5)}
.dash-kpi-badge{display:inline-flex;align-items:center;gap:3px;font-size:10px;padding:2px 7px;border-radius:20px;font-weight:600;margin-top:4px}
.kpi-ok{background:rgba(16,185,129,.2);color:#6ee7b7}
.kpi-warn{background:rgba(245,158,11,.2);color:#fcd34d}
.kpi-bad{background:rgba(239,68,68,.2);color:#fca5a5}

.dash-cards-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px;margin-bottom:14px}
.dash-card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:14px 16px}
.dash-card-ico{width:36px;height:36px;border-radius:9px;display:flex;align-items:center;justify-content:center;font-size:16px;margin-bottom:10px}
.dash-card-v{font-size:22px;font-weight:800;line-height:1;margin-bottom:4px}
.dash-card-l{font-size:11px;color:var(--ts);margin-bottom:4px}
.dash-card-trend{font-size:11px;font-weight:600}
.trend-up{color:var(--green)}.trend-dn{color:var(--red)}.trend-nt{color:var(--ts)}

.dash-table-card{background:var(--card);border:1px solid var(--border);border-radius:12px;overflow:hidden;margin-bottom:14px}
.dash-table-head{padding:12px 16px;border-bottom:1px solid var(--border);font-size:13px;font-weight:700;display:flex;align-items:center;justify-content:space-between}
.dash-table-head .badge{font-size:11px;padding:2px 8px;border-radius:20px;font-weight:600}
.dash-table-inner{overflow-x:auto}
.dash-table{width:100%;border-collapse:collapse;font-size:12.5px}
.dash-table th{padding:9px 14px;text-align:left;font-size:11px;font-weight:700;color:var(--tm);text-transform:uppercase;letter-spacing:.04em;border-bottom:1px solid var(--border);background:var(--bg);white-space:nowrap}
.dash-table td{padding:10px 14px;border-bottom:1px solid var(--border);vertical-align:middle}
.dash-table tr:last-child td{border-bottom:none}
.dash-table tr:hover td{background:rgba(139,92,246,.03)}
.dash-kv-grid{display:grid;grid-template-columns:1fr 1fr;gap:0;background:var(--card);border:1px solid var(--border);border-radius:12px;overflow:hidden;margin-bottom:14px}
.dash-kv-item{padding:11px 16px;border-bottom:1px solid var(--border);border-right:1px solid var(--border)}
.dash-kv-item:nth-child(2n){border-right:none}
.dash-kv-item:nth-last-child(-n+2){border-bottom:none}
.dash-kv-k{font-size:11px;color:var(--ts);margin-bottom:3px}
.dash-kv-v{font-size:13px;font-weight:600;color:var(--tp)}
.dash-risk-row{display:flex;flex-direction:column;gap:6px;margin-bottom:14px}
.dash-risk-item{display:flex;align-items:flex-start;gap:10px;background:var(--card);border:1px solid var(--border);border-radius:10px;padding:11px 14px}
.risk-dot{width:8px;height:8px;border-radius:50%;flex-shrink:0;margin-top:4px}
.risk-hi{background:var(--red)}.risk-md{background:var(--orange)}.risk-lo{background:var(--green)}
.dash-risk-t{font-size:13px;font-weight:600;margin-bottom:2px}
.dash-risk-s{font-size:12px;color:var(--ts);line-height:1.5}
.dash-timeline{display:flex;flex-direction:column;gap:0;background:var(--card);border:1px solid var(--border);border-radius:12px;overflow:hidden;margin-bottom:14px}
.dash-tl-item{display:flex;align-items:flex-start;gap:14px;padding:12px 16px;border-bottom:1px solid var(--border);position:relative}
.dash-tl-item:last-child{border-bottom:none}
.dash-tl-dot{width:10px;height:10px;border-radius:50%;background:var(--accent);flex-shrink:0;margin-top:4px}
.dash-tl-date{font-size:11px;color:var(--ts);min-width:70px;flex-shrink:0}
.dash-tl-t{font-size:13px;font-weight:600;margin-bottom:2px}
.dash-tl-s{font-size:12px;color:var(--ts)}

/* ── Modal ── */
.modal-overlay{position:fixed;inset:0;background:rgba(0,0,0,.45);z-index:300;display:flex;align-items:center;justify-content:center;backdrop-filter:blur(3px)}
.modal-overlay.hidden{display:none}
.modal-box{background:#fff;border-radius:16px;width:580px;max-width:95vw;box-shadow:0 24px 60px rgba(0,0,0,.18);max-height:90vh;display:flex;flex-direction:column;overflow:hidden}
.modal-head{padding:18px 20px 14px;border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;flex-shrink:0}
.modal-body{padding:18px 20px;overflow-y:auto;flex:1}
.modal-footer{padding:14px 20px;border-top:1px solid var(--border);display:flex;justify-content:flex-end;gap:8px;flex-shrink:0}
.modal-tabs{display:flex;gap:4px;margin-bottom:14px;background:var(--bg);border-radius:9px;padding:3px}
.modal-tab{flex:1;padding:7px;text-align:center;border-radius:7px;font-size:13px;font-weight:500;cursor:pointer;color:var(--ts);display:flex;align-items:center;justify-content:center;gap:5px;transition:all .15s}
.modal-tab.active{background:#fff;color:var(--tp);box-shadow:0 1px 4px rgba(0,0,0,.08);font-weight:600}
.modal-drop-zone{border:2px dashed var(--border);border-radius:10px;padding:30px 20px;text-align:center;cursor:pointer;transition:all .15s}
.modal-drop-zone:hover,.modal-drop-zone.drag{border-color:var(--purple);background:var(--pl)}
.modal-file-item{display:flex;align-items:center;gap:10px;padding:8px 12px;background:var(--bg);border-radius:8px;margin-bottom:6px;font-size:13px}
.modal-file-item .fi-ico{width:28px;height:28px;border-radius:7px;display:flex;align-items:center;justify-content:center;font-size:13px;flex-shrink:0}
.modal-file-item .fi-name{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-weight:500}
.modal-file-item .fi-sz{font-size:11px;color:var(--ts);white-space:nowrap}
.modal-file-item .fi-del{width:20px;height:20px;border:none;background:none;cursor:pointer;color:var(--tm);border-radius:4px;display:flex;align-items:center;justify-content:center;font-size:11px}
.modal-file-item .fi-del:hover{background:var(--rl);color:var(--red)}
.modal-kb-item{display:flex;align-items:center;gap:10px;padding:9px 14px;border-bottom:1px solid var(--border);cursor:pointer;transition:background .12s}
.modal-kb-item:last-child{border-bottom:none}
.modal-kb-item:hover{background:var(--bg)}
.modal-kb-item.sel{background:var(--pl)}
.modal-kb-item input[type=checkbox]{accent-color:var(--purple);width:14px;height:14px}
.dash-type-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.dash-type-card{border:1.5px solid var(--border);border-radius:10px;padding:12px;cursor:pointer;transition:all .15s;text-align:center}
.dash-type-card:hover{border-color:var(--purple)}
.dash-type-card.sel{border-color:var(--purple);background:var(--pl)}
.dtype-ico{font-size:22px;margin-bottom:6px}
.dtype-t{font-size:13px;font-weight:600;margin-bottom:3px}
.dtype-s{font-size:11px;color:var(--ts)}
</style>
</head>
<body>

<!-- ════════════════════ SIDEBAR ════════════════════ -->
<div id="sidebar">
  <div class="sb-head">
    <div class="sb-logo">
      <div class="sb-logo-ico"><i class="fas fa-brain"></i></div>
      <span class="sb-logo-txt">RAG 知识库</span>
    </div>
    <div class="sb-logo-sub">智能问答 · 知识管理</div>
  </div>

  <!-- Stats -->
  <div class="sb-stats">
    <div class="sb-stat">
      <div class="sb-stat-v" id="stat-docs">0</div>
      <div class="sb-stat-l">文档数量</div>
      <div class="sb-stat-b" style="color:var(--green)">↑ 知识库</div>
    </div>
    <div class="sb-stat">
      <div class="sb-stat-v" id="stat-chunks">0</div>
      <div class="sb-stat-l">知识片段</div>
      <div class="sb-stat-b" style="color:var(--orange)">→ 向量化</div>
    </div>
    <div class="sb-stat">
      <div class="sb-stat-v" id="stat-chats">0</div>
      <div class="sb-stat-l">问答次数</div>
      <div class="sb-stat-b" style="color:var(--accent)">↑ 累计</div>
    </div>
    <div class="sb-stat">
      <div class="sb-stat-v" id="stat-cats">0</div>
      <div class="sb-stat-l">分类数量</div>
      <div class="sb-stat-b" style="color:var(--purple)">→ 分类</div>
    </div>
  </div>

  <div class="sb-nav" id="sb-nav">
    <div class="sb-sec">功能导航</div>

    <!-- 1. 新建对话 -->
    <div class="nav-item" id="nav-new" onclick="newChat()">
      <div class="nav-l">
        <div class="nav-ico" style="background:var(--accent);color:#fff"><i class="fas fa-plus"></i></div>
        <div class="nav-txt">
          <div class="nav-lbl">新建对话</div>
          <div class="nav-sub">开启全新问答会话</div>
        </div>
      </div>
      <div class="nav-bdg nb-new">新建</div>
    </div>

    <!-- 2. Dashboard -->
    <div class="nav-item" id="nav-dash" onclick="window.open('/dashboard','_blank')">
      <div class="nav-l">
        <div class="nav-ico" style="background:var(--pl);color:var(--purple)"><i class="fas fa-th-large"></i></div>
        <div class="nav-txt">
          <div class="nav-lbl">Dashboard</div>
          <div class="nav-sub">智能数据仪表盘</div>
        </div>
      </div>
      <div class="nav-bdg" id="nav-dash-bdg" style="background:var(--pl);color:var(--purple);font-size:10px;font-weight:700;padding:2px 7px;border-radius:20px;flex-shrink:0">新</div>
    </div>

    <!-- 3. 知识库管理 -->
    <div class="nav-item" id="nav-kb" onclick="switchView('kb')">
      <div class="nav-l">
        <div class="nav-ico" style="background:var(--gl);color:var(--green)"><i class="fas fa-database"></i></div>
        <div class="nav-txt">
          <div class="nav-lbl">知识库管理</div>
          <div class="nav-sub">文档管理 · 搜索 · 统计</div>
        </div>
      </div>
      <div class="nav-bdg nb-green" id="nav-kb-bdg">0</div>
    </div>

    <!-- 3. 对话历史 (expandable in sidebar) -->
    <div class="nav-item" id="nav-hist-toggle" onclick="toggleHistory()">
      <div class="nav-l">
        <div class="nav-ico" style="background:var(--ol);color:var(--orange)"><i class="fas fa-history"></i></div>
        <div class="nav-txt">
          <div class="nav-lbl">对话历史</div>
          <div class="nav-sub">查看与恢复历史对话</div>
        </div>
      </div>
      <div style="display:flex;align-items:center;gap:6px">
        <div class="nav-bdg nb-orange" id="nav-hist-bdg">0</div>
        <i class="fas fa-chevron-down" id="hist-chevron" style="font-size:10px;color:var(--tm);transition:transform .2s"></i>
      </div>
    </div>

    <!-- History list (collapsible) -->
    <div id="hist-panel" style="margin:0 8px 6px;display:none">
      <div id="hist-list-inner"></div>
    </div>

  </div><!-- /sb-nav -->

  <div class="sb-bottom">
    <div style="font-size:11px;color:var(--tm);text-align:center;display:flex;align-items:center;justify-content:center;gap:6px">
      <span class="badge-dot"></span>RAG System · Powered by GPT
    </div>
  </div>
</div><!-- /sidebar -->


<!-- ════════════════════ MAIN ════════════════════ -->
<div id="main">

  <!-- ─── CHAT VIEW ─── -->
  <div class="view" id="view-chat">

    <!-- has-msgs 时显示的顶栏 -->
    <div class="chat-topbar" id="chat-topbar">
      <h1 id="chat-title">知识库问答</h1>
      <p>基于知识库内容，用自然语言直接提问</p>
    </div>

    <!-- 欢迎区（空状态居中展示） -->
    <div class="welcome-wrap" id="welcome-wrap">
      <div class="welcome-hero">
        <div class="hero-icon"><i class="fas fa-brain"></i></div>
        <h1>有什么想了解的？</h1>
        <p>我已接入您的知识库 —— 文档全文检索，实时语义匹配<br/>上传文档后，用自然语言直接提问</p>
      </div>
      <div class="gen-banner">
        <div class="gen-banner-l">
          <div class="gen-ico" style="background:var(--pl);color:var(--purple)"><i class="fas fa-th-large"></i></div>
          <div>
            <div class="gen-title">生成智能 Dashboard</div>
            <div class="gen-sub">AI 自动解析文档，生成结构化数据仪表盘</div>
          </div>
        </div>
        <button class="btn-primary" style="background:var(--purple);gap:6px" onclick="window.open('/dashboard','_blank')">
          <i class="fas fa-magic"></i>生成 Dashboard
        </button>
      </div>
      <div class="qgrid">
        <div class="qcard" onclick="quickAsk('知识库中有哪些文档？请列出所有文档名称和简要介绍')">
          <div class="qcard-ico">📚</div><div class="qcard-t">知识库概览</div><div class="qcard-s">查看已收录的文档列表</div>
        </div>
        <div class="qcard" onclick="quickAsk('请分析知识库中最重要的知识点，并按主题分类整理')">
          <div class="qcard-ico">🔍</div><div class="qcard-t">核心知识点</div><div class="qcard-s">提取并整理关键知识</div>
        </div>
        <div class="qcard" onclick="quickAsk('知识库中有没有互相矛盾或重复的内容？请指出')">
          <div class="qcard-ico">⚡</div><div class="qcard-t">内容分析</div><div class="qcard-s">检测重复与矛盾内容</div>
        </div>
        <div class="qcard" onclick="quickAsk('根据知识库内容，你能提出哪些改进或补充建议？')">
          <div class="qcard-ico">💡</div><div class="qcard-t">优化建议</div><div class="qcard-s">获取知识库改进建议</div>
        </div>
      </div>
    </div>

    <!-- Messages -->
    <div class="msgs" id="msgs"></div>



    <!-- Upload progress -->
    <div class="upl-prog hidden" id="upl-prog">
      <div class="spinner sp-dark"></div>
      <span id="upl-prog-txt">处理文件中...</span>
    </div>

    <!-- Input -->
    <div class="input-area">
      <div class="chip-bar">
        <div class="chip" onclick="quickAsk('帮我总结一下知识库的主要内容')"><i class="fas fa-chart-pie" style="color:var(--accent)"></i>内容总结</div>
        <div class="chip" onclick="quickAsk('知识库里有什么关于技术的内容？')"><i class="fas fa-microchip" style="color:var(--orange)"></i>技术检索</div>
        <div class="chip" onclick="quickAsk('请找出知识库中最常被提及的关键词')"><i class="fas fa-tags" style="color:var(--purple)"></i>高频关键词</div>
        <div class="chip" onclick="quickAsk('知识库覆盖了哪些主题领域？')"><i class="fas fa-map" style="color:var(--green)"></i>主题领域</div>
        <div class="chip" onclick="quickAsk('请对比分析知识库中不同文档的异同点')"><i class="fas fa-balance-scale" style="color:var(--red)"></i>对比分析</div>
      </div>
      <div class="input-wrap">
        <div class="file-prev-bar" id="file-prev-bar"></div>
        <div class="input-row">
          <textarea id="chat-input" placeholder="向知识库提问，或上传文件扩充知识库..." rows="1"
            onkeydown="handleKey(event)" oninput="autoResize(this)"></textarea>
          <div class="act-btns">
            <div class="ico-btn" title="上传文件（PDF/Word/Excel/图片/TXT等）">
              <i class="fas fa-paperclip"></i>
              <input type="file" id="file-upload" multiple
                accept=".pdf,.doc,.docx,.xls,.xlsx,.csv,.txt,.md,.png,.jpg,.jpeg,.gif,.webp,.bmp"
                onchange="handleFilesSelected(event)"/>
            </div>
            <button class="send-btn" id="send-btn" onclick="sendMessage()">
              <i class="fas fa-arrow-up" style="font-size:13px"></i>
            </button>
          </div>
        </div>
      </div>
    </div>
  </div><!-- /view-chat -->


  <!-- ─── KB VIEW ─── -->
  <div class="view" id="view-kb" style="display:none">
    <!-- Top bar -->
    <div class="kb-topbar">
      <div class="kb-topbar-inner">
        <div>
          <div style="display:flex;align-items:center;gap:10px">
            <button class="btn-outline" onclick="switchView('chat')" style="padding:5px 10px;font-size:12px">
              <i class="fas fa-arrow-left"></i>返回问答
            </button>
            <div>
              <div class="kb-title">知识库管理</div>
              <div class="kb-subtitle">管理文档资料，系统自动向量化，支持语义检索</div>
            </div>
          </div>
        </div>
        <div class="kb-actions">
          <button class="btn-outline" onclick="loadKbData()"><i class="fas fa-sync-alt"></i>刷新</button>
          <button class="btn-primary" onclick="openKbUpload()"><i class="fas fa-upload"></i>上传文档</button>
        </div>
      </div>
    </div>

    <!-- Stats row -->
    <div class="kb-stats-row" id="kb-stats-row">
      <div class="kb-stat-card">
        <div class="kb-stat-ico" style="background:var(--al);color:var(--accent)"><i class="fas fa-file-alt"></i></div>
        <div><div class="kb-stat-v" id="kb-st-docs">0</div><div class="kb-stat-l">文档总数</div></div>
      </div>
      <div class="kb-stat-card">
        <div class="kb-stat-ico" style="background:var(--gl);color:var(--green)"><i class="fas fa-puzzle-piece"></i></div>
        <div><div class="kb-stat-v" id="kb-st-chunks">0</div><div class="kb-stat-l">知识片段</div></div>
      </div>
      <div class="kb-stat-card">
        <div class="kb-stat-ico" style="background:var(--pl);color:var(--purple)"><i class="fas fa-tags"></i></div>
        <div><div class="kb-stat-v" id="kb-st-cats">0</div><div class="kb-stat-l">分类数量</div></div>
      </div>
      <div class="kb-stat-card">
        <div class="kb-stat-ico" style="background:var(--ol);color:var(--orange)"><i class="fas fa-hdd"></i></div>
        <div><div class="kb-stat-v" id="kb-st-size">0</div><div class="kb-stat-l">总大小</div></div>
      </div>
    </div>

    <!-- Toolbar: search + filter -->
    <div class="kb-toolbar">
      <div class="kb-search">
        <i class="fas fa-search" style="color:var(--tm);font-size:13px"></i>
        <input id="kb-search-input" placeholder="搜索文档名称、分类或内容预览..." oninput="filterDocs()"/>
        <span id="kb-search-clear" style="cursor:pointer;color:var(--tm);font-size:12px;display:none" onclick="clearSearch()">
          <i class="fas fa-times-circle"></i>
        </span>
      </div>
      <div class="kb-filter" id="kb-filter-bar">
        <div class="filter-btn active" data-cat="全部" onclick="setCatFilter(this,'全部')">全部</div>
      </div>
    </div>

    <!-- Bulk action bar -->
    <div class="kb-bulk-bar" id="kb-bulk-bar">
      <i class="fas fa-check-square" style="color:var(--accent)"></i>
      <span id="kb-sel-count">已选 0 项</span>
      <button class="btn-danger" onclick="bulkDelete()" style="padding:4px 12px;font-size:12px">
        <i class="fas fa-trash"></i>批量删除
      </button>
      <button class="btn-cancel" onclick="clearSelection()" style="padding:4px 12px;font-size:12px">取消</button>
    </div>

    <!-- Upload zone (inline, shown when empty) -->
    <div class="kb-upload-zone hidden" id="kb-empty-zone"
      onclick="document.getElementById('kb-file-input').click()"
      ondragover="kbDragOver(event)" ondragleave="kbDragLeave(event)" ondrop="kbDrop(event)">
      <div class="kbuz-ico"><i class="fas fa-cloud-upload-alt"></i></div>
      <p style="font-size:14px;font-weight:600;margin-bottom:6px">拖拽文件到此或点击上传</p>
      <p style="font-size:12px;color:var(--tm)">支持 PDF · Word · Excel · 图片 · TXT · Markdown · CSV</p>
      <input type="file" id="kb-file-input" multiple
        accept=".pdf,.doc,.docx,.xls,.xlsx,.csv,.txt,.md,.png,.jpg,.jpeg,.gif,.webp,.bmp"
        style="display:none" onchange="handleKbFiles(event)"/>
    </div>

    <!-- Doc table -->
    <div class="kb-body" id="kb-body">
      <table class="doc-table" id="doc-table">
        <thead>
          <tr>
            <th style="width:32px"><input type="checkbox" id="check-all" class="doc-check" onchange="toggleAllCheck(this)"/></th>
            <th>文档名称</th>
            <th>分类</th>
            <th>片段数</th>
            <th>大小</th>
            <th>上传时间</th>
            <th style="width:90px">操作</th>
          </tr>
        </thead>
        <tbody id="doc-tbody"></tbody>
      </table>
    </div>
  </div><!-- /view-kb -->

  <!-- ─── DASHBOARD VIEW ─── -->
  <div class="view" id="view-dash" style="display:none">
    <!-- Top bar -->
    <div class="dash-topbar">
      <div class="dash-topbar-inner">
        <div style="display:flex;align-items:center;gap:12px">
          <button class="btn-outline" onclick="switchView('chat')" style="padding:5px 10px;font-size:12px">
            <i class="fas fa-arrow-left"></i>返回问答
          </button>
          <div>
            <div class="dash-title" id="dash-title">智能 Dashboard</div>
            <div class="dash-subtitle" id="dash-subtitle">选择文档，AI 自动生成结构化数据仪表盘</div>
          </div>
        </div>
        <div style="display:flex;gap:8px;align-items:center">
          <div id="dash-status-badge" style="display:none"></div>
          <button class="btn-outline" id="dash-export-btn" style="display:none" onclick="exportDashboard()">
            <i class="fas fa-file-export"></i>导出
          </button>
          <button class="btn-primary" style="background:var(--purple)" onclick="openDashboardModal()">
            <i class="fas fa-magic"></i>新建 Dashboard
          </button>
        </div>
      </div>
    </div>

    <!-- Empty state -->
    <div class="dash-empty" id="dash-empty">
      <div class="dash-empty-ico"><i class="fas fa-th-large"></i></div>
      <div class="dash-empty-t">还没有 Dashboard</div>
      <div class="dash-empty-s">点击下方按钮，上传文件或选择知识库文档，AI 将自动生成数据仪表盘</div>
      <button class="btn-primary" style="background:var(--purple);margin-top:18px" onclick="openDashboardModal()">
        <i class="fas fa-magic"></i>生成 Dashboard
      </button>
    </div>

    <!-- Generating state -->
    <div class="dash-generating" id="dash-generating" style="display:none">
      <div class="dash-gen-card">
        <div class="dash-gen-spinner"></div>
        <div class="dash-gen-title">正在生成 Dashboard</div>
        <div class="dash-gen-sub" id="dash-gen-sub">AI 正在分析文档内容...</div>
        <div class="dash-gen-steps" id="dash-gen-steps">
          <div class="dash-step" id="dstep-1"><span class="dstep-ico">⏳</span><span class="dstep-txt">解析文档内容</span></div>
          <div class="dash-step" id="dstep-2"><span class="dstep-ico">⏳</span><span class="dstep-txt">提取关键指标</span></div>
          <div class="dash-step" id="dstep-3"><span class="dstep-ico">⏳</span><span class="dstep-txt">结构化数据处理</span></div>
          <div class="dash-step" id="dstep-4"><span class="dstep-ico">⏳</span><span class="dstep-txt">生成可视化布局</span></div>
          <div class="dash-step" id="dstep-5"><span class="dstep-ico">⏳</span><span class="dstep-txt">渲染 Dashboard</span></div>
        </div>
        <div class="dash-gen-progress">
          <div class="dash-gen-prog-bar" id="dash-gen-prog-bar" style="width:0%"></div>
        </div>
        <div class="dash-gen-pct" id="dash-gen-pct">0%</div>
      </div>
    </div>

    <!-- Dashboard content -->
    <div class="dash-content" id="dash-content" style="display:none">
      <!-- Sub-nav -->
      <div class="dash-subnav" id="dash-subnav"></div>
      <!-- Body area with left-nav + main panel -->
      <div class="dash-body">
        <div class="dash-leftnav" id="dash-leftnav"></div>
        <div class="dash-main" id="dash-main"></div>
        <!-- Right AI panel -->
        <div class="dash-right" id="dash-right">
          <div class="dash-right-head">
            <div class="dash-right-avatar"><i class="fas fa-robot"></i></div>
            <div>
              <div class="dash-right-title">AI 分析助手</div>
              <div class="dash-right-sub">基于当前 Dashboard 内容</div>
            </div>
          </div>
          <div class="dash-right-chips" id="dash-right-chips"></div>
          <div class="dash-right-msgs" id="dash-right-msgs"></div>
          <div class="dash-right-input">
            <input id="dash-ask-input" placeholder="提问关于此文档..." onkeydown="if(event.key==='Enter')dashAsk()"/>
            <button onclick="dashAsk()"><i class="fas fa-arrow-up"></i></button>
          </div>
        </div>
      </div>
    </div>
  </div><!-- /view-dash -->

</div><!-- /main -->


<!-- ─── DOC DETAIL PANEL ─── -->
<div class="doc-detail-overlay hidden" id="doc-detail-overlay" onclick="closeDetail(event)">
  <div class="doc-detail-panel">
    <div class="ddp-head">
      <div class="ddp-title" id="ddp-title">文档详情</div>
      <button class="ddp-close" onclick="closeDetailPanel()"><i class="fas fa-times"></i></button>
    </div>
    <div class="ddp-meta" id="ddp-meta"></div>
    <div class="ddp-body">
      <div style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.05em;color:var(--tm);margin-bottom:8px">内容预览（前 3000 字）</div>
      <div class="ddp-content" id="ddp-content"></div>
    </div>
    <div class="ddp-footer">
      <button class="btn-primary" id="ddp-ask-btn" onclick="askAboutDoc()">
        <i class="fas fa-comments"></i>就此文档提问
      </button>
      <button class="btn-danger" id="ddp-del-btn" onclick="deleteCurrentDoc()">
        <i class="fas fa-trash"></i>删除
      </button>
    </div>
  </div>
</div>

<!-- ─── TOAST ─── -->
<div id="toast"><i class="fas fa-check-circle"></i><span id="toast-msg"></span></div>

<!-- ─── DASHBOARD MODAL ─── -->
<div class="modal-overlay hidden" id="dash-modal" onclick="closeDashModalOutside(event)">
  <div class="modal-box">
    <div class="modal-head">
      <div style="display:flex;align-items:center;gap:10px">
        <div style="width:34px;height:34px;background:var(--pl);border-radius:9px;display:flex;align-items:center;justify-content:center;color:var(--purple);font-size:15px"><i class="fas fa-magic"></i></div>
        <div>
          <div style="font-size:15px;font-weight:700">生成智能 Dashboard</div>
          <div style="font-size:12px;color:var(--ts);margin-top:1px">上传新文件或选择已有知识库文档</div>
        </div>
      </div>
      <button class="ddp-close" onclick="closeDashModal()"><i class="fas fa-times"></i></button>
    </div>
    <div class="modal-body">
      <!-- Tab switcher -->
      <div class="modal-tabs">
        <div class="modal-tab active" id="mtab-upload" onclick="switchModalTab('upload')"><i class="fas fa-upload"></i>上传新文件</div>
        <div class="modal-tab" id="mtab-kb" onclick="switchModalTab('kb')"><i class="fas fa-database"></i>从知识库选择</div>
      </div>
      <!-- Upload tab -->
      <div id="modal-upload-area">
        <div class="modal-drop-zone" id="modal-drop-zone"
          onclick="document.getElementById('modal-file-input').click()"
          ondragover="modalDragOver(event)" ondragleave="modalDragLeave(event)" ondrop="modalDrop(event)">
          <div style="font-size:32px;color:var(--tm);margin-bottom:10px"><i class="fas fa-cloud-upload-alt"></i></div>
          <div style="font-size:14px;font-weight:600;margin-bottom:4px">拖拽文件到此处或点击上传</div>
          <div style="font-size:12px;color:var(--tm)">支持 PDF · Word · Excel · TXT · Markdown</div>
          <input type="file" id="modal-file-input" multiple
            accept=".pdf,.doc,.docx,.xls,.xlsx,.csv,.txt,.md"
            style="display:none" onchange="handleModalFiles(event)"/>
        </div>
        <div id="modal-file-list" style="margin-top:10px"></div>
      </div>
      <!-- KB select tab -->
      <div id="modal-kb-area" style="display:none">
        <div style="font-size:12px;color:var(--ts);margin-bottom:8px">选择知识库中的文档（可多选）：</div>
        <div id="modal-kb-list" style="max-height:260px;overflow-y:auto;border:1px solid var(--border);border-radius:8px"></div>
      </div>
      <!-- Dashboard type -->
      <div style="margin-top:14px">
        <div style="font-size:12px;font-weight:600;margin-bottom:8px;color:var(--tp)">Dashboard 类型</div>
        <div class="dash-type-grid">
          <div class="dash-type-card sel" id="dtype-auto" onclick="selectDashType('auto')">
            <div class="dtype-ico">🤖</div><div class="dtype-t">智能识别</div><div class="dtype-s">AI 自动判断最优布局</div>
          </div>
          <div class="dash-type-card" id="dtype-credit" onclick="selectDashType('credit')">
            <div class="dtype-ico">💰</div><div class="dtype-t">信贷分析</div><div class="dtype-s">财务指标 · 风险 · 条款</div>
          </div>
          <div class="dash-type-card" id="dtype-report" onclick="selectDashType('report')">
            <div class="dtype-ico">📊</div><div class="dtype-t">数据报告</div><div class="dtype-s">数据摘要 · 趋势 · 图表</div>
          </div>
          <div class="dash-type-card" id="dtype-general" onclick="selectDashType('general')">
            <div class="dtype-ico">📋</div><div class="dtype-t">通用摘要</div><div class="dtype-s">文档概览 · 要点提取</div>
          </div>
        </div>
      </div>
    </div>
    <div class="modal-footer">
      <button class="btn-cancel" onclick="closeDashModal()">取消</button>
      <button class="btn-primary" style="background:var(--purple)" id="modal-gen-btn" onclick="startGenerateDashboard()">
        <i class="fas fa-magic"></i>开始生成
      </button>
    </div>
  </div>
</div>


<script>
// ══════════════════════════════════════════════════════════════════
// STATE
// ══════════════════════════════════════════════════════════════════
let isStreaming = false
let pendingFiles = []
let currentView = 'chat'
let histOpen = false
let allDocs = []
let catFilter = '全部'
let searchQ = ''
let selectedDocIds = new Set()
let detailDocId = null
// session-based history: each "new chat" is a session
let sessions = []   // [{id, title, msgs:[], timestamp}]
let currentSessionId = null

// ══════════════════════════════════════════════════════════════════
// VIEW SWITCHING
// ══════════════════════════════════════════════════════════════════
function switchView(v) {
  currentView = v
  const chat = document.getElementById('view-chat')
  const kb   = document.getElementById('view-kb')
  const dash = document.getElementById('view-dash')
  chat.style.display = v === 'chat' ? 'flex' : 'none'
  kb.style.display   = v === 'kb'   ? 'flex' : 'none'
  dash.style.display = v === 'dash' ? 'flex' : 'none'
  document.getElementById('nav-kb').classList.toggle('active', v === 'kb')
  document.getElementById('nav-dash').classList.toggle('active', v === 'dash')
  if (v === 'kb') loadKbData()
}

// ══════════════════════════════════════════════════════════════════
// NEW CHAT
// ══════════════════════════════════════════════════════════════════
function newChat(restoreSession) {
  switchView('chat')
  // Save current session if has messages
  const msgs = document.getElementById('msgs')
  if (msgs.children.length > 0 && currentSessionId) {
    const sess = sessions.find(s => s.id === currentSessionId)
    if (sess) {
      sess.msgs = Array.from(msgs.querySelectorAll('.msg')).map(el => ({
        role: el.classList.contains('user') ? 'user' : 'assistant',
        html: el.querySelector('.msg-cnt')?.innerHTML || '',
        time: el.querySelector('.msg-time')?.textContent || '',
        sources: Array.from(el.querySelectorAll('.src-tag')).map(t => t.textContent.trim()),
        isReport: !!el.querySelector('.report-badge'),
        reportBadgeHtml: el.querySelector('.report-badge')?.outerHTML || '',
      }))
    }
  }

  if (restoreSession) {
    // Load that session
    const sess = sessions.find(s => s.id === restoreSession)
    if (!sess) return
    currentSessionId = restoreSession
    msgs.innerHTML = ''
    msgs.classList.remove('has-msgs')
    const wwR1 = document.getElementById('welcome-wrap'); if(wwR1) wwR1.style.display = 'none'
    const ctR1 = document.getElementById('chat-topbar'); if(ctR1) ctR1.classList.add('has-msgs')
    document.getElementById('chat-title').textContent = sess.title || '对话记录'
    sess.msgs.forEach(m => {
      const div = document.createElement('div')
      div.className = 'msg ' + m.role
      const avIco = m.role === 'user' ? 'fa-user' : 'fa-robot'
      let inner = ''
      if (m.isReport && m.reportBadgeHtml) {
        inner = \`\${m.reportBadgeHtml}<div class="msg-cnt">\${m.html}</div>\`
      } else {
        inner = \`<div class="msg-cnt">\${m.html}</div>\`
      }
      if (m.sources?.length) {
        inner += '<div class="msg-srcs">' + m.sources.map(s => \`<span class="src-tag">\${s}</span>\`).join('') + '</div>'
      }
      inner += \`<div class="msg-time">\${m.time}</div>\`
      div.innerHTML = \`<div class="msg-av"><i class="fas \${avIco}"></i></div><div class="msg-bbl">\${inner}</div>\`
      msgs.appendChild(div)
    })
    msgs.scrollTop = msgs.scrollHeight
    renderHistList()
    return
  }

  // Brand new session
  const id = 'sess-' + Date.now()
  currentSessionId = id
  sessions.unshift({ id, title: '新对话', msgs: [], timestamp: new Date().toISOString() })
  // Keep max 50 sessions
  if (sessions.length > 50) sessions.pop()

  msgs.innerHTML = ''
  msgs.classList.remove('has-msgs')
  const wwN = document.getElementById('welcome-wrap'); if(wwN) wwN.style.display = ''
  const ctN = document.getElementById('chat-topbar'); if(ctN) ctN.classList.remove('has-msgs')
  document.getElementById('chat-title').textContent = '知识库问答'
  const input = document.getElementById('chat-input')
  input.value = ''; input.style.height = 'auto'
  pendingFiles = []; renderFilePreviews()
  renderHistList()
  showToast('已开启新对话', 'success')
}

// ══════════════════════════════════════════════════════════════════
// HISTORY PANEL (inline in sidebar)
// ══════════════════════════════════════════════════════════════════
function toggleHistory() {
  histOpen = !histOpen
  const panel = document.getElementById('hist-panel')
  const chev = document.getElementById('hist-chevron')
  panel.style.display = histOpen ? 'block' : 'none'
  chev.style.transform = histOpen ? 'rotate(180deg)' : ''
  document.getElementById('nav-hist-toggle').classList.toggle('active', histOpen)
  if (histOpen) renderHistList()
}

function renderHistList() {
  const container = document.getElementById('hist-list-inner')
  const serverSessions = sessions.filter(s => s.msgs.length > 0 || s.id === currentSessionId)
  if (!serverSessions.length) {
    container.innerHTML = '<div class="hist-empty"><i class="fas fa-comment-slash" style="font-size:20px;opacity:.2;display:block;margin-bottom:6px"></i>暂无对话记录</div>'
    return
  }
  container.innerHTML = ''

  // Show max 8, then "more" button
  const show = serverSessions.slice(0, 8)
  show.forEach(sess => {
    const isActive = sess.id === currentSessionId
    const d = document.createElement('div')
    d.className = 'hist-item' + (isActive ? ' active-sess' : '')
    const time = new Date(sess.timestamp).toLocaleDateString('zh-CN',{month:'2-digit',day:'2-digit'})
    const msgCount = sess.msgs.length
    d.innerHTML = \`
      <div class="hist-item-q">\${sess.title || '新对话'}</div>
      <div class="hist-item-meta">
        <span>\${time}</span>
        <span>\${msgCount} 条消息</span>
        \${isActive ? '<span style="color:var(--accent)">● 当前</span>' : ''}
      </div>
      <button class="hist-item-del" onclick="deleteSession('\${sess.id}',event)" title="删除">
        <i class="fas fa-times"></i>
      </button>
    \`
    d.addEventListener('click', (e) => {
      if (e.target.closest('.hist-item-del')) return
      newChat(sess.id)
      if (window.innerWidth < 768) toggleHistory()
    })
    container.appendChild(d)
  })

  if (serverSessions.length > 8) {
    const more = document.createElement('div')
    more.className = 'hist-expand'
    more.innerHTML = \`<i class="fas fa-ellipsis-h"></i>还有 \${serverSessions.length - 8} 条记录\`
    more.onclick = () => showAllHistory()
    container.appendChild(more)
  }

  // update badge
  document.getElementById('nav-hist-bdg').textContent = serverSessions.length
}

function deleteSession(id, e) {
  e.stopPropagation()
  sessions = sessions.filter(s => s.id !== id)
  if (currentSessionId === id) {
    newChat()
  }
  renderHistList()
  showToast('已删除对话', 'info')
}

function showAllHistory() {
  // Switch to a full history list overlay (simple full-screen)
  // For now, just expand the list
  const container = document.getElementById('hist-list-inner')
  const serverSessions = sessions.filter(s => s.msgs.length > 0 || s.id === currentSessionId)
  container.innerHTML = ''
  serverSessions.forEach(sess => {
    const isActive = sess.id === currentSessionId
    const d = document.createElement('div')
    d.className = 'hist-item' + (isActive ? ' active-sess' : '')
    const time = new Date(sess.timestamp).toLocaleDateString('zh-CN',{month:'2-digit',day:'2-digit'})
    d.innerHTML = \`
      <div class="hist-item-q">\${sess.title || '新对话'}</div>
      <div class="hist-item-meta"><span>\${time}</span><span>\${sess.msgs.length} 条</span>\${isActive ? '<span style="color:var(--accent)">● 当前</span>' : ''}</div>
      <button class="hist-item-del" onclick="deleteSession('\${sess.id}',event)"><i class="fas fa-times"></i></button>
    \`
    d.addEventListener('click', (e) => {
      if (e.target.closest('.hist-item-del')) return
      newChat(sess.id)
    })
    container.appendChild(d)
  })
}

// ══════════════════════════════════════════════════════════════════
// KB DATA
// ══════════════════════════════════════════════════════════════════
const FILE_ICONS = {
  pdf:{ico:'fa-file-pdf',col:'#ef4444',bg:'#fef2f2'},
  doc:{ico:'fa-file-word',col:'#2563eb',bg:'#dbeafe'},
  docx:{ico:'fa-file-word',col:'#2563eb',bg:'#dbeafe'},
  xls:{ico:'fa-file-excel',col:'#10b981',bg:'#d1fae5'},
  xlsx:{ico:'fa-file-excel',col:'#10b981',bg:'#d1fae5'},
  csv:{ico:'fa-file-csv',col:'#10b981',bg:'#d1fae5'},
  txt:{ico:'fa-file-alt',col:'#6b7280',bg:'#f3f4f6'},
  md:{ico:'fa-file-code',col:'#6b7280',bg:'#f3f4f6'},
  png:{ico:'fa-file-image',col:'#8b5cf6',bg:'#f5f3ff'},
  jpg:{ico:'fa-file-image',col:'#8b5cf6',bg:'#f5f3ff'},
  jpeg:{ico:'fa-file-image',col:'#8b5cf6',bg:'#f5f3ff'},
  gif:{ico:'fa-file-image',col:'#8b5cf6',bg:'#f5f3ff'},
  webp:{ico:'fa-file-image',col:'#8b5cf6',bg:'#f5f3ff'},
  bmp:{ico:'fa-file-image',col:'#8b5cf6',bg:'#f5f3ff'},
}
function getFI(name) {
  const ext = (name.split('.').pop()||'').toLowerCase()
  return FILE_ICONS[ext] || {ico:'fa-file',col:'#9ca3af',bg:'#f3f4f6'}
}
function fmtSize(b) {
  if (b < 1024) return b+'B'
  if (b < 1048576) return (b/1024).toFixed(1)+'KB'
  return (b/1048576).toFixed(1)+'MB'
}
function fmtTotalSize(bytes) {
  if (bytes < 1024) return bytes+'B'
  if (bytes < 1048576) return (bytes/1024).toFixed(0)+'KB'
  return (bytes/1048576).toFixed(1)+'MB'
}
function getCategory(name) {
  const ext = (name.split('.').pop()||'').toLowerCase()
  if (['png','jpg','jpeg','gif','webp','bmp'].includes(ext)) return '图片资料'
  if (['xls','xlsx','csv'].includes(ext)) return '数据表格'
  if (['doc','docx'].includes(ext)) return '产品文档'
  if (ext === 'pdf') return '通用'
  return '通用'
}

async function loadKbData() {
  try {
    const r = await fetch('/api/documents')
    allDocs = await r.json()
    renderKbStats()
    renderCatFilters()
    renderDocTable()
  } catch(e) { showToast('加载失败: '+e.message,'error') }
}

function renderKbStats() {
  const totalSize = allDocs.reduce((s,d) => s+d.size, 0)
  const cats = new Set(allDocs.map(d=>d.category)).size
  const chunks = allDocs.reduce((s,d) => s+d.chunkCount, 0)
  document.getElementById('kb-st-docs').textContent = allDocs.length
  document.getElementById('kb-st-chunks').textContent = chunks
  document.getElementById('kb-st-cats').textContent = cats
  document.getElementById('kb-st-size').textContent = fmtTotalSize(totalSize)
}

function renderCatFilters() {
  const cats = [...new Set(allDocs.map(d => d.category))]
  const bar = document.getElementById('kb-filter-bar')
  bar.innerHTML = ''
  const allBtn = document.createElement('div')
  allBtn.className = 'filter-btn active'
  allBtn.dataset.cat = '\u5168\u90e8'
  allBtn.textContent = '\u5168\u90e8'
  allBtn.onclick = function(){ setCatFilter(this, '\u5168\u90e8') }
  bar.appendChild(allBtn)
  cats.forEach(c => {
    const b = document.createElement('div')
    b.className = 'filter-btn'
    b.dataset.cat = c
    b.textContent = c
    b.onclick = function(){ setCatFilter(this, c) }
    bar.appendChild(b)
  })
}
function setCatFilter(el, cat) {
  catFilter = cat
  document.querySelectorAll('#kb-filter-bar .filter-btn').forEach(b => b.classList.toggle('active', b.dataset.cat === cat))
  renderDocTable()
}
function filterDocs() {
  searchQ = document.getElementById('kb-search-input').value.trim().toLowerCase()
  document.getElementById('kb-search-clear').style.display = searchQ ? 'inline' : 'none'
  renderDocTable()
}
function clearSearch() {
  document.getElementById('kb-search-input').value = ''
  searchQ = ''
  document.getElementById('kb-search-clear').style.display = 'none'
  renderDocTable()
}

function renderDocTable() {
  const tbody = document.getElementById('doc-tbody')
  const emptyZone = document.getElementById('kb-empty-zone')
  if (!allDocs.length) {
    tbody.innerHTML = ''
    emptyZone.classList.remove('hidden')
    document.getElementById('doc-table').style.display = 'none'
    return
  }
  emptyZone.classList.add('hidden')
  document.getElementById('doc-table').style.display = ''

  let filtered = allDocs
  if (catFilter !== '全部') filtered = filtered.filter(d => d.category === catFilter)
  if (searchQ) filtered = filtered.filter(d =>
    d.name.toLowerCase().includes(searchQ) ||
    d.category.toLowerCase().includes(searchQ) ||
    d.preview.toLowerCase().includes(searchQ)
  )

  if (!filtered.length) {
    tbody.innerHTML = \`<tr><td colspan="7" style="text-align:center;padding:40px;color:var(--tm)">
      <i class="fas fa-search" style="font-size:24px;opacity:.2;display:block;margin-bottom:8px"></i>
      未找到匹配的文档
    </td></tr>\`
    return
  }

  tbody.innerHTML = filtered.map(d => {
    const fi = getFI(d.name)
    const date = new Date(d.createdAt).toLocaleDateString('zh-CN',{month:'2-digit',day:'2-digit',year:'2-digit'})
    const checked = selectedDocIds.has(d.id)
    return \`<tr>
      <td><input type="checkbox" class="doc-check" \${checked?'checked':''} onchange="toggleCheck('\${d.id}',this)"/></td>
      <td>
        <div class="doc-ico-cell">
          <div class="doc-ico-wrap" style="background:\${fi.bg}"><i class="fas \${fi.ico}" style="color:\${fi.col}"></i></div>
          <div>
            <div class="doc-name-cell" title="\${d.name}">\${d.name}</div>
            <div class="doc-preview-cell">\${d.preview}</div>
          </div>
        </div>
      </td>
      <td><span class="cat-badge \${d.category}">\${d.category}</span></td>
      <td style="color:var(--ts)">\${d.chunkCount}</td>
      <td style="color:var(--ts)">\${fmtSize(d.size)}</td>
      <td style="color:var(--ts)">\${date}</td>
      <td>
        <div class="row-actions">
          <button class="row-btn preview" title="预览详情" onclick="openDetail('\${d.id}')"><i class="fas fa-eye"></i></button>
          <button class="row-btn ask" title="就此文档提问" onclick="askDoc('\${d.name}')"><i class="fas fa-comments"></i></button>
          <button class="row-btn del" title="删除" onclick="deleteDocById('\${d.id}','\${d.name}')"><i class="fas fa-trash"></i></button>
        </div>
      </td>
    </tr>\`
  }).join('')
}

// Checkbox selection
function toggleCheck(id, el) {
  if (el.checked) selectedDocIds.add(id)
  else selectedDocIds.delete(id)
  updateBulkBar()
}
function toggleAllCheck(el) {
  const checkboxes = document.querySelectorAll('#doc-tbody .doc-check')
  checkboxes.forEach(cb => {
    cb.checked = el.checked
    const row = cb.closest('tr')
    const btn = row.querySelector('.row-btn.del')
    // find doc id from delete button onclick
    const onclick = btn?.getAttribute('onclick') || ''
    const match = onclick.match(/'([^']+)'/)
    if (match) {
      if (el.checked) selectedDocIds.add(match[1])
      else selectedDocIds.delete(match[1])
    }
  })
  updateBulkBar()
}
function clearSelection() {
  selectedDocIds.clear()
  document.querySelectorAll('#doc-tbody .doc-check').forEach(cb => cb.checked = false)
  const all = document.getElementById('check-all')
  if (all) all.checked = false
  updateBulkBar()
}
function updateBulkBar() {
  const bar = document.getElementById('kb-bulk-bar')
  if (selectedDocIds.size > 0) {
    bar.classList.add('show')
    document.getElementById('kb-sel-count').textContent = \`已选 \${selectedDocIds.size} 项\`
  } else {
    bar.classList.remove('show')
  }
}
async function bulkDelete() {
  if (!confirm(\`确定删除选中的 \${selectedDocIds.size} 个文档？此操作不可撤销。\`)) return
  for (const id of selectedDocIds) {
    await fetch('/api/documents/'+id, { method:'DELETE' })
  }
  selectedDocIds.clear()
  updateBulkBar()
  showToast('批量删除完成', 'success')
  loadKbData()
  loadStats()
}
async function deleteDocById(id, name) {
  if (!confirm(\`确定删除「\${name}」？\`)) return
  await fetch('/api/documents/'+id, { method:'DELETE' })
  showToast('已删除「'+name+'」','success')
  loadKbData(); loadStats()
}
function askDoc(name) {
  switchView('chat')
  const q = \`请针对文档「\${name}」中的内容，详细介绍其主要知识点和核心内容。\`
  document.getElementById('chat-input').value = q
  autoResize(document.getElementById('chat-input'))
  sendMessage()
}

// ── Doc detail panel ──
async function openDetail(id) {
  detailDocId = id
  document.getElementById('doc-detail-overlay').classList.remove('hidden')
  document.getElementById('ddp-title').textContent = '加载中...'
  document.getElementById('ddp-meta').innerHTML = ''
  document.getElementById('ddp-content').textContent = ''
  try {
    const r = await fetch('/api/documents/'+id)
    const d = await r.json()
    const fi = getFI(d.name)
    document.getElementById('ddp-title').textContent = d.name
    document.getElementById('ddp-meta').innerHTML = \`
      <div class="ddp-meta-item"><i class="fas fa-tag"></i>\${d.category}</div>
      <div class="ddp-meta-item"><i class="fas fa-puzzle-piece"></i>\${d.chunkCount} 个知识片段</div>
      <div class="ddp-meta-item"><i class="fas fa-hdd"></i>\${fmtSize(d.size)}</div>
      <div class="ddp-meta-item"><i class="fas fa-clock"></i>\${new Date(d.createdAt).toLocaleString('zh-CN')}</div>
      <div class="ddp-meta-item"><i class="fas \${fi.ico}" style="color:\${fi.col}"></i>\${(d.fileType||'').toUpperCase()}</div>
    \`
    document.getElementById('ddp-content').textContent = d.content
  } catch(e) {
    document.getElementById('ddp-title').textContent = '加载失败'
    document.getElementById('ddp-content').textContent = e.message
  }
}
function closeDetailPanel() {
  document.getElementById('doc-detail-overlay').classList.add('hidden')
  detailDocId = null
}
function closeDetail(e) {
  if (e.target.id === 'doc-detail-overlay') closeDetailPanel()
}
function askAboutDoc() {
  const name = document.getElementById('ddp-title').textContent
  closeDetailPanel()
  askDoc(name)
}
async function deleteCurrentDoc() {
  if (!detailDocId) return
  const name = document.getElementById('ddp-title').textContent
  if (!confirm(\`确定删除「\${name}」？\`)) return
  await fetch('/api/documents/'+detailDocId, { method:'DELETE' })
  closeDetailPanel()
  showToast('已删除「'+name+'」','success')
  loadKbData(); loadStats()
}

// ── KB Upload ──
function openKbUpload() {
  document.getElementById('kb-file-input').click()
}
async function handleKbFiles(e) {
  const files = Array.from(e.target.files)
  e.target.value = ''
  if (!files.length) return
  const prog = document.getElementById('upl-prog')
  const progTxt = document.getElementById('upl-prog-txt')
  // Switch back to chat to show progress? No, stay in KB view - show a local indicator
  let done = 0
  for (const f of files) {
    progTxt.textContent = \`正在处理 \${f.name} (\${done+1}/\${files.length})...\`
    prog.classList.remove('hidden')
    try {
      const text = await extractTextFromFile(f)
      const resp = await fetch('/api/documents', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({ name:f.name, content:text, category:getCategory(f.name), fileType:(f.name.split('.').pop()||'').toLowerCase() })
      })
      const d = await resp.json()
      if (d.error) throw new Error(d.error)
      done++
    } catch(err) { showToast('处理失败: '+f.name,'error') }
  }
  prog.classList.add('hidden')
  if (done > 0) showToast(\`已添加 \${done} 个文档\`,'success')
  loadKbData(); loadStats()
}
function kbDragOver(e) { e.preventDefault(); e.currentTarget.classList.add('drag') }
function kbDragLeave(e) { e.currentTarget.classList.remove('drag') }
async function kbDrop(e) {
  e.preventDefault(); e.currentTarget.classList.remove('drag')
  const files = Array.from(e.dataTransfer.files)
  const fakeEvt = { target: { files }, }
  await handleKbFiles({ target: { files }, })
}

// ══════════════════════════════════════════════════════════════════
// FILE PARSING
// ══════════════════════════════════════════════════════════════════
async function extractTextFromFile(file) {
  const ext = (file.name.split('.').pop()||'').toLowerCase()
  if (['txt','md','csv'].includes(ext)) {
    return new Promise((res,rej) => {
      const r = new FileReader(); r.onload = e => res(e.target.result); r.onerror = rej; r.readAsText(file)
    })
  }
  if (['png','jpg','jpeg','gif','webp','bmp'].includes(ext)) {
    return new Promise((res,rej) => {
      const r = new FileReader()
      r.onload = async e => {
        try {
          const resp = await fetch('/api/vision',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image:e.target.result,fileName:file.name})})
          const d = await resp.json(); res(d.text || \`[图片: \${file.name}]\`)
        } catch(e2) { res(\`[图片: \${file.name}]\`) }
      }; r.onerror = rej; r.readAsDataURL(file)
    })
  }
  return new Promise((res,rej) => {
    const r = new FileReader()
    r.onload = async e => {
      try {
        const b64 = btoa(String.fromCharCode(...new Uint8Array(e.target.result)))
        const resp = await fetch('/api/parse-file',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({fileName:file.name,fileType:ext,data:b64})})
        const d = await resp.json(); res(d.text || \`[\${ext.toUpperCase()}: \${file.name}]\`)
      } catch(e2) { res(\`[\${ext.toUpperCase()}: \${file.name}]\`) }
    }; r.onerror = rej; r.readAsArrayBuffer(file)
  })
}

// ══════════════════════════════════════════════════════════════════
// FILE PREVIEW (in chat input)
// ══════════════════════════════════════════════════════════════════
function handleFilesSelected(e) {
  Array.from(e.target.files).forEach(f => {
    const id = 'f'+Date.now()+Math.random().toString(36).slice(2)
    pendingFiles.push({file:f,name:f.name,size:f.size,status:'pending',id})
  })
  e.target.value = ''
  renderFilePreviews()
}
function renderFilePreviews() {
  const bar = document.getElementById('file-prev-bar')
  if (!pendingFiles.length) { bar.innerHTML = ''; return }
  bar.innerHTML = pendingFiles.map(f => {
    const fi = getFI(f.name)
    const statusIco = f.status==='processing' ? '<span class="spinner sp-dark" style="width:11px;height:11px"></span>'
      : f.status==='done' ? '<i class="fas fa-check" style="color:var(--green);font-size:10px"></i>'
      : f.status==='error' ? '<i class="fas fa-exclamation-circle" style="color:var(--red);font-size:10px"></i>'
      : ''
    return \`<div class="f-chip \${f.status}" id="fchip-\${f.id}">
      <i class="fas \${fi.ico} f-chip-ico" style="color:\${fi.col}"></i>
      <span class="f-chip-nm" title="\${f.name}">\${f.name}</span>
      <span class="f-chip-sz">\${fmtSize(f.size)}</span>
      \${statusIco}
      \${f.status!=='processing' ? \`<button class="f-chip-del" onclick="removeFile('\${f.id}')"><i class="fas fa-times"></i></button>\` : ''}
    </div>\`
  }).join('')
}
function removeFile(id) { pendingFiles = pendingFiles.filter(f=>f.id!==id); renderFilePreviews() }

async function processPendingFiles() {
  const toProcess = pendingFiles.filter(f=>f.status==='pending')
  if (!toProcess.length) return
  const prog = document.getElementById('upl-prog')
  const progTxt = document.getElementById('upl-prog-txt')
  prog.classList.remove('hidden')
  let done = 0
  for (const pf of toProcess) {
    pf.status = 'processing'; renderFilePreviews()
    progTxt.textContent = \`处理 \${pf.name} (\${done+1}/\${toProcess.length})...\`
    try {
      const text = await extractTextFromFile(pf.file)
      const resp = await fetch('/api/documents',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:pf.name,content:text,category:getCategory(pf.name),fileType:(pf.name.split('.').pop()||'').toLowerCase()})})
      const d = await resp.json()
      if (d.error) throw new Error(d.error)
      pf.status = 'done'; done++
    } catch(e) { pf.status = 'error'; showToast('处理失败: '+pf.name,'error') }
    renderFilePreviews()
  }
  prog.classList.add('hidden')
  loadStats()
  if (done > 0) showToast(\`已添加 \${done} 个文档到知识库\`,'success')
  setTimeout(() => { pendingFiles = pendingFiles.filter(f=>f.status!=='done'); renderFilePreviews() }, 3000)
}

// ══════════════════════════════════════════════════════════════════
// REPORT PANEL
// ══════════════════════════════════════════════════════════════════





// ══════════════════════════════════════════════════════════════════
// CHAT
// ══════════════════════════════════════════════════════════════════
function handleKey(e) { if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();sendMessage()} }
function autoResize(el) { el.style.height='auto'; el.style.height=Math.min(el.scrollHeight,96)+'px' }
function quickAsk(q) { document.getElementById('chat-input').value=q; autoResize(document.getElementById('chat-input')); sendMessage() }

async function sendMessage() {
  if (isStreaming) return
  const hasPending = pendingFiles.some(f=>f.status==='pending')
  if (hasPending) { await processPendingFiles(); if (!document.getElementById('chat-input').value.trim()) return }
  const input = document.getElementById('chat-input'); const q = input.value.trim(); if (!q) return
  isStreaming = true; document.getElementById('send-btn').disabled = true
  input.value = ''; input.style.height = 'auto'
  // appendMsg will toggle welcome/msgs automatically
  // Ensure session exists
  if (!currentSessionId) newChat()

  appendMsg('user', q)
  addTyping()

  try {
    const res = await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q})})
    if (!res.ok) { const e=await res.json(); throw new Error(e.error) }
    const reader = res.body.getReader(); const dec = new TextDecoder()
    let answer='', contentEl=null; const msgId='msg-'+Date.now()
    while(true) {
      const {done,value} = await reader.read(); if(done) break
      for (const line of dec.decode(value).split('\\n').filter(l=>l.startsWith('data:'))) {
        const payload=line.slice(5).trim(); if(!payload) continue
        try {
          const data = JSON.parse(payload)
          if (data.type==='sources') {
            document.getElementById('typing-ind')?.remove()
            const div = document.createElement('div'); div.className = 'msg assistant'
            const srcs = data.sources?.length ? '<div class="msg-srcs">'+data.sources.map(s=>\`<span class="src-tag"><i class="fas fa-link" style="margin-right:3px;font-size:10px"></i>\${s}</span>\`).join('')+'</div>' : ''
            div.innerHTML = \`<div class="msg-av"><i class="fas fa-robot"></i></div>
              <div class="msg-bbl">
                <div class="msg-cnt" id="cnt-\${msgId}"></div>
                \${srcs}
                <div class="msg-time" id="t-\${msgId}"></div>
              </div>\`
            document.getElementById('msgs').appendChild(div)
            contentEl = document.getElementById('cnt-'+msgId)
          } else if (data.type==='token' && contentEl) {
            answer += data.token
            contentEl.innerHTML = marked.parse ? marked.parse(answer) : answer
            document.getElementById('msgs').scrollTop = 99999
          } else if (data.type==='done') {
            const t = document.getElementById('t-'+msgId)
            if(t) t.textContent = new Date().toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit'})
            loadStats(); saveCurrentSession()
          }
        } catch(e){}
      }
    }
  } catch(e) {
    document.getElementById('typing-ind')?.remove()
    appendMsg('assistant','❌ 请求失败: '+e.message)
  }
  isStreaming = false; document.getElementById('send-btn').disabled = false; input.focus()
}

function appendMsg(role, text) {
  const el = document.getElementById('msgs')
  // Switch to chat mode on first message
  if (!el.classList.contains('has-msgs')) {
    el.classList.add('has-msgs')
    const ww = document.getElementById('welcome-wrap')
    if (ww) ww.style.display = 'none'
    const ct = document.getElementById('chat-topbar')
    if (ct) ct.classList.add('has-msgs')
  }
  const div = document.createElement('div'); div.className = 'msg '+role
  const avIco = role==='user' ? 'fa-user' : 'fa-robot'
  const cnt = role==='user' ? text.replace(/</g,'&lt;') : (marked.parse ? marked.parse(text) : text)
  const time = new Date().toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit'})
  div.innerHTML = \`<div class="msg-av"><i class="fas \${avIco}"></i></div>
    <div class="msg-bbl"><div class="msg-cnt">\${cnt}</div><div class="msg-time">\${time}</div></div>\`
  el.appendChild(div); el.scrollTop = el.scrollHeight
}

function addTyping(txt='正在检索知识库...') {
  const el = document.getElementById('msgs')
  const div = document.createElement('div'); div.className='msg assistant'; div.id='typing-ind'
  div.innerHTML=\`<div class="msg-av"><i class="fas fa-robot"></i></div>
    <div class="msg-bbl"><div class="msg-cnt">
      <div class="thinking"><div class="typing-dots"><span></span><span></span><span></span></div>\${txt}</div>
    </div></div>\`
  el.appendChild(div); el.scrollTop = el.scrollHeight
}

function saveCurrentSession() {
  if (!currentSessionId) return
  const sess = sessions.find(s => s.id === currentSessionId)
  if (!sess) return
  const msgs = document.getElementById('msgs')
  // Update title from first user message
  const firstUser = msgs.querySelector('.msg.user .msg-cnt')
  if (firstUser) {
    sess.title = firstUser.textContent.trim().slice(0, 28) + (firstUser.textContent.length > 28 ? '...' : '')
  }
  sess.timestamp = new Date().toISOString()
  if (histOpen) renderHistList()
  document.getElementById('nav-hist-bdg').textContent = sessions.filter(s=>s.msgs.length>0||s.id===currentSessionId).length
}

// ══════════════════════════════════════════════════════════════════
// STATS
// ══════════════════════════════════════════════════════════════════
async function loadStats() {
  try {
    const r = await fetch('/api/stats'); const d = await r.json()
    document.getElementById('stat-docs').textContent = d.totalDocs
    document.getElementById('stat-chunks').textContent = d.totalChunks
    document.getElementById('stat-chats').textContent = d.chatCount
    document.getElementById('stat-cats').textContent = d.categories
    document.getElementById('nav-kb-bdg').textContent = d.totalDocs
  } catch(e){}
}

// ══════════════════════════════════════════════════════════════════
// TOAST
// ══════════════════════════════════════════════════════════════════
function showToast(msg, type='success') {
  const t = document.getElementById('toast')
  const iconMap = {success:'fa-check-circle',error:'fa-exclamation-circle',info:'fa-info-circle'}
  t.querySelector('i').className = 'fas '+(iconMap[type]||'fa-info-circle')
  t.className = 'show '+type
  document.getElementById('toast-msg').textContent = msg
  clearTimeout(t._timer)
  t._timer = setTimeout(()=>t.classList.remove('show'), 3200)
}

// ══════════════════════════════════════════════════════════════════
// INIT
// ══════════════════════════════════════════════════════════════════
loadStats()
newChat()

// ══════════════════════════════════════════════════════════════════
// DASHBOARD
// ══════════════════════════════════════════════════════════════════
let dashModalFiles = []
let dashModalTab = 'upload'
let dashType = 'auto'
let dashData = null          // parsed dashboard JSON
let dashSection = 'overview' // current left-nav section
let currentDashDocIds = []

// ── Modal ──────────────────────────────────────────────────────────
function openDashboardModal() {
  // Pre-load KB list
  loadModalKbList()
  document.getElementById('dash-modal').classList.remove('hidden')
}
function closeDashModal() {
  document.getElementById('dash-modal').classList.add('hidden')
}
function closeDashModalOutside(e) {
  if (e.target === document.getElementById('dash-modal')) closeDashModal()
}

function switchModalTab(t) {
  dashModalTab = t
  document.getElementById('mtab-upload').classList.toggle('active', t === 'upload')
  document.getElementById('mtab-kb').classList.toggle('active', t === 'kb')
  document.getElementById('modal-upload-area').style.display = t === 'upload' ? '' : 'none'
  document.getElementById('modal-kb-area').style.display = t === 'kb' ? '' : 'none'
}

function selectDashType(t) {
  dashType = t
  document.querySelectorAll('.dash-type-card').forEach(el => el.classList.remove('sel'))
  document.getElementById('dtype-'+t).classList.add('sel')
}

// ── Modal file handling ───────────────────────────────────────────
function handleModalFiles(e) {
  const files = Array.from(e.target.files)
  files.forEach(f => { if (!dashModalFiles.find(x => x.name === f.name)) dashModalFiles.push(f) })
  renderModalFileList()
}
function modalDragOver(e) { e.preventDefault(); document.getElementById('modal-drop-zone').classList.add('drag') }
function modalDragLeave(e) { document.getElementById('modal-drop-zone').classList.remove('drag') }
function modalDrop(e) {
  e.preventDefault()
  document.getElementById('modal-drop-zone').classList.remove('drag')
  const files = Array.from(e.dataTransfer.files)
  files.forEach(f => { if (!dashModalFiles.find(x => x.name === f.name)) dashModalFiles.push(f) })
  renderModalFileList()
}
function renderModalFileList() {
  const container = document.getElementById('modal-file-list')
  if (!dashModalFiles.length) { container.innerHTML = ''; return }
  container.innerHTML = dashModalFiles.map((f,i) => {
    const ext = (f.name.split('.').pop()||'').toLowerCase()
    const fi = getFI(f.name)
    return \`<div class="modal-file-item">
      <div class="fi-ico" style="background:\${fi.bg}"><i class="fas \${fi.ico}" style="color:\${fi.col}"></i></div>
      <div class="fi-name">\${f.name}</div>
      <div class="fi-sz">\${fmtSize(f.size)}</div>
      <button class="fi-del" onclick="removeModalFile(\${i})"><i class="fas fa-times"></i></button>
    </div>\`
  }).join('')
}
function removeModalFile(i) {
  dashModalFiles.splice(i, 1)
  renderModalFileList()
}

// ── KB select ─────────────────────────────────────────────────────
async function loadModalKbList() {
  try {
    const r = await fetch('/api/documents')
    const docs = await r.json()
    const container = document.getElementById('modal-kb-list')
    if (!docs.length) {
      container.innerHTML = '<div style="padding:20px;text-align:center;color:var(--tm);font-size:13px">知识库暂无文档，请先上传</div>'
      return
    }
    container.innerHTML = docs.map(d => {
      const fi = getFI(d.name)
      return \`<div class="modal-kb-item" id="mkb-\${d.id}" onclick="toggleKbSel('\${d.id}')">
        <input type="checkbox" id="mkbc-\${d.id}" onclick="event.stopPropagation();toggleKbSel('\${d.id}')"/>
        <div style="width:26px;height:26px;border-radius:7px;background:\${fi.bg};display:flex;align-items:center;justify-content:center;flex-shrink:0">
          <i class="fas \${fi.ico}" style="color:\${fi.col};font-size:12px"></i>
        </div>
        <div style="flex:1;min-width:0">
          <div style="font-size:13px;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">\${d.name}</div>
          <div style="font-size:11px;color:var(--ts)">\${d.category} · \${d.chunkCount} 片段 · \${fmtSize(d.size)}</div>
        </div>
      </div>\`
    }).join('')
  } catch(e) { console.error(e) }
}

function toggleKbSel(id) {
  const cb = document.getElementById('mkbc-'+id)
  const row = document.getElementById('mkb-'+id)
  cb.checked = !cb.checked
  row.classList.toggle('sel', cb.checked)
}

function getSelectedKbIds() {
  return Array.from(document.querySelectorAll('#modal-kb-list .modal-kb-item.sel')).map(el => el.id.replace('mkb-',''))
}

// ── Generate Dashboard ────────────────────────────────────────────
async function startGenerateDashboard() {
  const kbIds = getSelectedKbIds()
  const hasFiles = dashModalFiles.length > 0
  const hasKb = dashModalTab === 'kb' && kbIds.length > 0

  if (!hasFiles && !hasKb) {
    showToast('\u8bf7\u9009\u62e9\u6587\u4ef6\u6216\u77e5\u8bc6\u5e93\u6587\u6863', 'error'); return
  }

  closeDashModal()
  switchView('dash')
  showDashGenerating()

  try {
    // Step 1: Upload new files if any
    let docIds = [...kbIds]
    if (hasFiles && dashModalFiles.length > 0) {
      updateDashStep(1, 'active', '\u6b63\u5728\u89e3\u6790\u5e76\u4e0a\u4f20\u6587\u4ef6...')
      for (const file of dashModalFiles) {
        const text = await readFileText(file)
        const res = await fetch('/api/documents', {
          method: 'POST',
          headers: {'Content-Type':'application/json'},
          body: JSON.stringify({ name: file.name, content: text, category: getCategory(file.name), fileType: file.name.split('.').pop()?.toLowerCase() || 'text' })
        })
        const data = await res.json()
        if (data.id) docIds.push(data.id)
      }
    }
    updateDashStep(1, 'done')
    setDashProgress(20)

    // Step 2: Validate documents
    updateDashStep(2, 'active', '\u6b63\u5728\u63d0\u53d6\u5173\u952e\u6307\u6807...')
    if (!docIds.length) throw new Error('\u65e0\u6cd5\u83b7\u53d6\u6587\u6863\u5185\u5bb9')
    currentDashDocIds = docIds
    await sleep(300)
    updateDashStep(2, 'done')
    setDashProgress(40)

    // Step 3: Structured processing
    updateDashStep(3, 'active', '\u6b63\u5728\u7ed3\u6784\u5316\u6570\u636e\u5904\u7406...')
    await sleep(400)
    updateDashStep(3, 'done')
    setDashProgress(60)

    // Step 4: Call backend /api/dashboard to generate JSON via LLM
    updateDashStep(4, 'active', '\u6b63\u5728\u751f\u6210\u53ef\u89c6\u5316\u5e03\u5c40...')
    const dashJson = await callDashLLM(docIds, dashType)
    updateDashStep(4, 'done')
    setDashProgress(85)

    // Step 5: Render
    updateDashStep(5, 'active', '\u6b63\u5728\u6e32\u67d3 Dashboard...')
    await sleep(300)

    // Parse JSON
    let parsed = null
    try {
      const jsonMatch = dashJson.match(/\{[\s\S]*\}/)
      if (jsonMatch) parsed = JSON.parse(jsonMatch[0])
    } catch(e) {
      console.error('JSON parse error:', e, dashJson.slice(0, 200))
    }

    if (!parsed || !parsed.sections) {
      // Fallback: fetch doc info and build basic dashboard
      const docDetails = []
      for (const id of docIds) {
        try {
          const r = await fetch('/api/documents/' + id)
          docDetails.push(await r.json())
        } catch(e) {}
      }
      parsed = buildFallbackDashboard(docDetails)
    }

    dashData = parsed
    updateDashStep(5, 'done')
    setDashProgress(100)
    await sleep(500)

    renderDashboard(dashData)
  } catch(e) {
    console.error('Dashboard gen error:', e)
    showToast('\u751f\u6210\u5931\u8d25: ' + e.message, 'error')
    // Show fallback dashboard
    const r = await fetch('/api/documents')
    const docs = await r.json()
    if (docs.length) {
      const docDetails = []
      for (const d of docs.slice(0,3)) {
        const r2 = await fetch('/api/documents/' + d.id)
        docDetails.push(await r2.json())
      }
      dashData = buildFallbackDashboard(docDetails)
      renderDashboard(dashData)
    } else {
      switchView('dash')
      document.getElementById('dash-empty').style.display = ''
      document.getElementById('dash-generating').style.display = 'none'
    }
  }
}

async function callDashLLM(docIds, dashType) {
  // Call the backend /api/dashboard endpoint which handles LLM prompt building
  return new Promise(async (resolve) => {
    try {
      const controller = new AbortController()
      const timeoutId = setTimeout(() => controller.abort(), 90000)
      const res = await fetch('/api/dashboard', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({ docIds: docIds, dashType: dashType || 'auto' }),
        signal: controller.signal
      })
      clearTimeout(timeoutId)
      let fullText = ''
      const reader = res.body.getReader()
      const dec = new TextDecoder()
      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        for (const line of dec.decode(value).split('\\n').filter(l => l.startsWith('data:'))) {
          const payload = line.slice(5).trim()
          if (payload === '[DONE]') continue
          try {
            const d = JSON.parse(payload)
            if (d.type === 'token') fullText += d.token
            if (d.type === 'done' && d.fullText) fullText = d.fullText
          } catch {}
        }
      }
      resolve(fullText)
    } catch(e) {
      resolve('')
    }
  })
}

function buildFallbackDashboard(docs) {
  const mainDoc = docs[0] || {}
  const content = mainDoc.content || ''
  // Extract some basic info
  const lines = content.split('\\n').filter(l => l.trim()).slice(0, 30)
  const kpis = []
  const kvItems = []

  // Try to extract numbers and key-value pairs from content
  const numMatches = content.match(/[\$￥][\d,.]+[MBK万亿]?/g) || []
  const uniqNums = [...new Set(numMatches)].slice(0, 6)

  docs.forEach((d, i) => {
    kpis.push({ value: d.chunkCount?.toString() || '—', label: d.name?.slice(0,15) || \`文档\${i+1}\`, sub: d.category || '', status: 'ok' })
    kvItems.push({ k: '文档名称', v: d.name || '—' })
    kvItems.push({ k: '分类', v: d.category || '通用' })
    kvItems.push({ k: '知识片段', v: \`\${d.chunkCount || 0} 个\` })
    kvItems.push({ k: '文件大小', v: fmtSize(d.size || 0) })
  })

  const contentPreview = lines.slice(0, 10).map(l => ({ k: '—', v: l.slice(0, 60) }))

  return {
    title: mainDoc.name || '知识库 Dashboard',
    subtitle: \`基于 \${docs.length} 份文档生成 · \${new Date().toLocaleDateString('zh-CN')}\`,
    tags: [...new Set(docs.map(d => d.category || '通用'))],
    sections: [
      {
        id: 'overview', label: '概览', icon: 'fa-home',
        blocks: [
          {
            type: 'hero_band',
            title: mainDoc.name || '文档概览',
            subtitle: mainDoc.category || '知识库内容',
            tags: docs.map(d => d.name?.slice(0,10) || '').filter(Boolean),
            kpis: kpis.slice(0, 4)
          },
          { type: 'kv_grid', title: '文档信息', items: kvItems.slice(0, 8) },
        ]
      },
      {
        id: 'content', label: '内容摘要', icon: 'fa-file-alt',
        blocks: [
          {
            type: 'table',
            title: '文档列表',
            badge: \`共 \${docs.length} 份\`,
            badgeColor: '#eff6ff',
            badgeTextColor: '#2563eb',
            cols: ['文档名', '分类', '片段数', '大小'],
            rows: docs.map(d => [d.name || '—', d.category || '通用', \`\${d.chunkCount || 0}\`, fmtSize(d.size || 0)])
          }
        ]
      },
      {
        id: 'details', label: '内容预览', icon: 'fa-search',
        blocks: [
          {
            type: 'kv_grid',
            title: '内容摘要',
            items: lines.slice(0, 12).map(l => ({ k: '段落', v: l.slice(0, 80) }))
          }
        ]
      }
    ],
    ai_chips: ['总结文档要点', '提取关键数据', '分析主要内容', '给出改进建议']
  }
}

// ── Render Dashboard ──────────────────────────────────────────────
function renderDashboard(data) {
  document.getElementById('dash-empty').style.display = 'none'
  document.getElementById('dash-generating').style.display = 'none'
  document.getElementById('dash-content').style.display = 'flex'

  // Update topbar
  document.getElementById('dash-title').textContent = data.title || 'Dashboard'
  document.getElementById('dash-subtitle').textContent = data.subtitle || ''

  // Status badge
  const badge = document.getElementById('dash-status-badge')
  badge.style.display = 'flex'
  badge.innerHTML = \`<span style="display:inline-flex;align-items:center;gap:5px;font-size:12px;font-weight:600;background:var(--gl);color:var(--green);padding:4px 11px;border-radius:20px"><span class="badge-dot"></span>已生成</span>\`
  document.getElementById('dash-export-btn').style.display = ''

  // Sub-nav (tabs)
  const subnav = document.getElementById('dash-subnav')
  subnav.innerHTML = data.tags?.map(t => \`<span class="hero-tag" style="background:var(--pl);color:var(--purple);border-radius:20px;padding:4px 10px;font-size:11px;margin:auto 0">\${t}</span>\`).join(' ') || ''

  // Left nav
  const leftnav = document.getElementById('dash-leftnav')
  leftnav.innerHTML = '<div class="dash-leftnav-sec">导航</div>' +
    data.sections.map(s => \`<div class="dash-leftnav-item\${s.id === dashSection ? ' active' : ''}" onclick="selectDashSection('\${s.id}')">
      <i class="fas \${s.icon || 'fa-circle'}" style="margin-right:7px;font-size:11px;opacity:.7"></i>\${s.label}
    </div>\`).join('')

  // Render first section
  dashSection = data.sections[0]?.id || 'overview'
  renderDashSection(data.sections[0])

  // Right panel chips
  const chips = document.getElementById('dash-right-chips')
  chips.innerHTML = (data.ai_chips || ['总结要点', '分析数据', '提取关键信息', '评估风险'])
    .map(q => \`<div class="dash-right-chip" onclick="dashAskQuick('\${q}')">\${q}</div>\`).join('')
}

function selectDashSection(id) {
  dashSection = id
  document.querySelectorAll('.dash-leftnav-item').forEach(el => el.classList.remove('active'))
  const items = document.querySelectorAll('.dash-leftnav-item')
  items.forEach(el => { if (el.textContent.trim().includes(dashData?.sections?.find(s=>s.id===id)?.label)) el.classList.add('active') })
  const sec = dashData?.sections?.find(s => s.id === id)
  if (sec) renderDashSection(sec)
  // Also update left nav active state by re-rendering
  const leftnav = document.getElementById('dash-leftnav')
  if (dashData) {
    leftnav.innerHTML = '<div class="dash-leftnav-sec">导航</div>' +
      dashData.sections.map(s => \`<div class="dash-leftnav-item\${s.id === id ? ' active' : ''}" onclick="selectDashSection('\${s.id}')">
        <i class="fas \${s.icon || 'fa-circle'}" style="margin-right:7px;font-size:11px;opacity:.7"></i>\${s.label}
      </div>\`).join('')
  }
}

function renderDashSection(sec) {
  const main = document.getElementById('dash-main')
  if (!sec) { main.innerHTML = ''; return }
  main.innerHTML = sec.blocks.map(b => renderBlock(b)).join('')
}

function renderBlock(b) {
  switch(b.type) {
    case 'hero_band': return renderHeroBand(b)
    case 'kv_grid':   return renderKvGrid(b)
    case 'cards_row': return renderCardsRow(b)
    case 'table':     return renderTable(b)
    case 'risk_list': return renderRiskList(b)
    case 'timeline':  return renderTimeline(b)
    default: return \`<div class="dash-section"><div class="dash-section-title">\${b.title||''}</div><div style="color:var(--ts);font-size:13px">\${JSON.stringify(b).slice(0,200)}</div></div>\`
  }
}

function renderHeroBand(b) {
  const kpiHtml = (b.kpis||[]).map(k => {
    const statusCls = k.status === 'ok' ? 'kpi-ok' : k.status === 'warn' ? 'kpi-warn' : k.status === 'bad' ? 'kpi-bad' : ''
    return \`<div class="dash-kpi">
      <div class="dash-kpi-v">\${k.value||'—'}</div>
      <div class="dash-kpi-l">\${k.label||''}</div>
      \${k.sub ? \`<div class="dash-kpi-sub">\${k.sub}</div>\` : ''}
      \${statusCls ? \`<div class="dash-kpi-badge \${statusCls}">\${k.status==='ok'?'✓ 正常':k.status==='warn'?'⚠ 注意':'✗ 异常'}</div>\` : ''}
    </div>\`
  }).join('')
  const tagsHtml = (b.tags||[]).map(t => \`<span class="hero-tag">\${t}</span>\`).join('')
  return \`<div class="dash-hero-band">
    <h2>\${b.title||''}</h2>
    <div class="hero-meta">\${b.subtitle ? \`<span>\${b.subtitle}</span>\` : ''}\${tagsHtml}</div>
    \${kpiHtml ? \`<div class="dash-kpi-row">\${kpiHtml}</div>\` : ''}
  </div>\`
}

function renderKvGrid(b) {
  const items = (b.items||[]).map(it =>
    \`<div class="dash-kv-item"><div class="dash-kv-k">\${it.k||''}</div><div class="dash-kv-v">\${it.v||'—'}</div></div>\`
  ).join('')
  return \`<div class="dash-section">
    \${b.title ? \`<div class="dash-section-title"><i class="fas fa-list" style="color:var(--tm)"></i>\${b.title}</div>\` : ''}
    <div class="dash-kv-grid">\${items}</div>
  </div>\`
}

function renderCardsRow(b) {
  const cards = (b.items||[]).map(it => {
    const trendCls = it.trendType === 'up' ? 'trend-up' : it.trendType === 'down' ? 'trend-dn' : 'trend-nt'
    return \`<div class="dash-card">
      \${it.ico ? \`<div class="dash-card-ico" style="background:\${it.bg||'var(--bg)'}">\${it.ico}</div>\` : ''}
      <div class="dash-card-v" style="color:\${it.color||'var(--tp)'}">\${it.value||'—'}</div>
      <div class="dash-card-l">\${it.label||''}</div>
      \${it.trend ? \`<div class="dash-card-trend \${trendCls}">\${it.trend}</div>\` : ''}
    </div>\`
  }).join('')
  return \`<div class="dash-section">
    \${b.title ? \`<div class="dash-section-title">\${b.title}</div>\` : ''}
    <div class="dash-cards-row">\${cards}</div>
  </div>\`
}

function renderTable(b) {
  const thead = (b.cols||[]).map(c => \`<th>\${c}</th>\`).join('')
  const tbody = (b.rows||[]).map(r =>
    \`<tr>\${(Array.isArray(r)?r:[r]).map(c => \`<td>\${c||'—'}</td>\`).join('')}</tr>\`
  ).join('')
  return \`<div class="dash-table-card">
    <div class="dash-table-head">
      <span>\${b.title||'数据表'}</span>
      \${b.badge ? \`<span class="badge" style="background:\${b.badgeColor||'var(--gl)'};color:\${b.badgeTextColor||'var(--green)'}">\${b.badge}</span>\` : ''}
    </div>
    <div class="dash-table-inner">
      <table class="dash-table">
        \${thead ? \`<thead><tr>\${thead}</tr></thead>\` : ''}
        <tbody>\${tbody}</tbody>
      </table>
    </div>
  </div>\`
}

function renderRiskList(b) {
  const items = (b.items||[]).map(it => {
    const lvl = it.level === 'hi' ? 'risk-hi' : it.level === 'md' ? 'risk-md' : 'risk-lo'
    const lblMap = { hi:'高风险', md:'中风险', lo:'低风险' }
    return \`<div class="dash-risk-item">
      <div class="risk-dot \${lvl}" title="\${lblMap[it.level]||''}"></div>
      <div><div class="dash-risk-t">\${it.title||''}</div><div class="dash-risk-s">\${it.desc||''}</div></div>
    </div>\`
  }).join('')
  return \`<div class="dash-section">
    \${b.title ? \`<div class="dash-section-title"><i class="fas fa-shield-alt" style="color:var(--orange)"></i>\${b.title}</div>\` : ''}
    <div class="dash-risk-row">\${items}</div>
  </div>\`
}

function renderTimeline(b) {
  const items = (b.items||[]).map(it =>
    \`<div class="dash-tl-item">
      <div class="dash-tl-dot" style="background:\${it.color||'var(--accent)'}"></div>
      <div class="dash-tl-date">\${it.date||''}</div>
      <div><div class="dash-tl-t">\${it.title||''}</div><div class="dash-tl-s">\${it.desc||''}</div></div>
    </div>\`
  ).join('')
  return \`<div class="dash-section">
    \${b.title ? \`<div class="dash-section-title"><i class="fas fa-stream" style="color:var(--accent)"></i>\${b.title}</div>\` : ''}
    <div class="dash-timeline">\${items}</div>
  </div>\`
}

// ── Progress helpers ──────────────────────────────────────────────
function showDashGenerating() {
  document.getElementById('dash-empty').style.display = 'none'
  document.getElementById('dash-generating').style.display = 'flex'
  document.getElementById('dash-content').style.display = 'none'
  // Reset steps
  for (let i = 1; i <= 5; i++) {
    const el = document.getElementById('dstep-'+i)
    el.className = 'dash-step'
    el.querySelector('.dstep-ico').textContent = '⏳'
  }
  setDashProgress(0)
  document.getElementById('dash-gen-sub').textContent = 'AI 正在分析文档内容...'
}

function updateDashStep(n, state, txt) {
  const el = document.getElementById('dstep-'+n)
  if (!el) return
  el.className = 'dash-step ' + state
  const ico = el.querySelector('.dstep-ico')
  if (state === 'active') { ico.textContent = '🔄'; if(txt) document.getElementById('dash-gen-sub').textContent = txt }
  if (state === 'done')   { ico.textContent = '✅' }
}

function setDashProgress(pct) {
  document.getElementById('dash-gen-prog-bar').style.width = pct + '%'
  document.getElementById('dash-gen-pct').textContent = pct + '%'
}

function sleep(ms) { return new Promise(r => setTimeout(r, ms)) }

// ── Right panel AI ────────────────────────────────────────────────
function dashAskQuick(q) {
  document.getElementById('dash-ask-input').value = q
  dashAsk()
}

async function dashAsk() {
  const input = document.getElementById('dash-ask-input')
  const q = input.value.trim()
  if (!q) return
  input.value = ''
  const msgs = document.getElementById('dash-right-msgs')
  msgs.innerHTML += \`<div class="dash-msg user">\${q}</div>\`
  msgs.scrollTop = msgs.scrollHeight
  // Use quickAsk to chat
  const thinkDiv = document.createElement('div')
  thinkDiv.className = 'dash-msg assistant'
  thinkDiv.innerHTML = '<i class="fas fa-circle-notch fa-spin" style="color:var(--purple)"></i> 思考中...'
  msgs.appendChild(thinkDiv)
  msgs.scrollTop = msgs.scrollHeight

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ question: q })
    })
    let answer = ''
    const reader = res.body.getReader()
    const dec = new TextDecoder()
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      for (const line of dec.decode(value).split('\\n').filter(l => l.startsWith('data:'))) {
        const payload = line.slice(5).trim()
        try {
          const d = JSON.parse(payload)
          if (d.type === 'token') { answer += d.token; thinkDiv.innerHTML = answer }
        } catch {}
      }
    }
    if (!answer) thinkDiv.innerHTML = '暂时无法回答，请检查 AI 服务状态。'
  } catch(e) {
    thinkDiv.innerHTML = '请求失败: ' + e.message
  }
  msgs.scrollTop = msgs.scrollHeight
}

// ── Export ────────────────────────────────────────────────────────
function exportDashboard() {
  if (!dashData) return
  const blob = new Blob([JSON.stringify(dashData, null, 2)], {type:'application/json'})
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = (dashData.title || 'dashboard') + '.json'
  a.click()
  showToast('Dashboard 已导出', 'success')
}

// ── Read file helper ──────────────────────────────────────────────
async function readFileText(file) {
  return new Promise((resolve) => {
    const ext = (file.name.split('.').pop()||'').toLowerCase()
    if (['png','jpg','jpeg','gif','webp','bmp'].includes(ext)) {
      const reader = new FileReader()
      reader.onload = async e => {
        try {
          const r = await fetch('/api/vision', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({image: e.target.result, fileName: file.name}) })
          const d = await r.json()
          resolve(d.text || \`[图片: \${file.name}]\`)
        } catch { resolve(\`[图片: \${file.name}]\`) }
      }
      reader.readAsDataURL(file)
    } else if (['pdf','doc','docx','xls','xlsx'].includes(ext)) {
      const reader = new FileReader()
      reader.onload = async e => {
        try {
          const base64 = e.target.result.split(',')[1]
          const r = await fetch('/api/parse-file', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({fileName:file.name,fileType:ext,data:base64}) })
          const d = await r.json()
          resolve(d.text || \`[文件: \${file.name}]\`)
        } catch { resolve(\`[文件: \${file.name}]\`) }
      }
      reader.readAsDataURL(file)
    } else {
      const reader = new FileReader()
      reader.onload = e => resolve(e.target.result || '')
      reader.readAsText(file)
    }
  })
}
</script>
</body>
</html>`)

})

export default app
