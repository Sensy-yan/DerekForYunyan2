import { Hono } from 'hono'
import { cors } from 'hono/cors'

const app = new Hono()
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

// ── Config ───────────────────────────────────────────────────────────────────
const OPENAI_API_KEY = process.env.GENSPARK_TOKEN || ''
const OPENAI_BASE_URL = 'https://www.genspark.ai/api/llm_proxy/v1'

// ── Helpers ───────────────────────────────────────────────────────────────────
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

async function embed(texts: string[]): Promise<number[][]> {
  const res = await fetch(`${OPENAI_BASE_URL}/embeddings`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${OPENAI_API_KEY}` },
    body: JSON.stringify({ model: 'text-embedding-3-small', input: texts }),
  })
  const data = await res.json() as any
  if (!data.data) throw new Error(data.error?.message || 'Embedding failed')
  return data.data.map((d: any) => d.embedding)
}

async function chatLLM(messages: { role: string; content: string }[], stream = false) {
  return fetch(`${OPENAI_BASE_URL}/chat/completions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${OPENAI_API_KEY}` },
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
    const chunks = chunkText(content)
    const embeddings = await embed(chunks)
    const doc: Document = {
      id: crypto.randomUUID(), name, content,
      category: category || '通用',
      fileType: fileType || 'text',
      size: new TextEncoder().encode(content).length,
      createdAt: new Date().toISOString(),
      chunks, embeddings,
    }
    documents.set(doc.id, doc)
    return c.json({ id: doc.id, name: doc.name, chunkCount: chunks.length })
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

    const [qEmb] = await embed([question])
    const scored: { text: string; docName: string; score: number }[] = []
    for (const doc of documents.values()) {
      for (let i = 0; i < doc.chunks.length; i++) {
        scored.push({ text: doc.chunks[i], docName: doc.name, score: cosineSim(qEmb, doc.embeddings[i]) })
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

    const upstream = await chatLLM(messages, true)
    if (!upstream.body) throw new Error('No stream body')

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

    const docSummaries = docs.map(d => `【${d.name}】(${d.category})\n${d.content.slice(0, 600)}`).join('\n\n---\n\n')
    const reportPrompts: Record<string, string> = {
      summary: `请为以下知识库内容生成一份完整的综合摘要报告，包括：\n1. 知识库整体概况\n2. 各文档核心内容摘要\n3. 主要知识点归纳\n4. 内容分类与主题分布\n\n请用Markdown格式输出，结构清晰。`,
      analysis: `请对以下知识库内容进行深度分析报告，包括：\n1. 内容覆盖度分析\n2. 关键信息提取\n3. 知识关联性分析\n4. 存在的信息空白或不足\n5. 改进建议\n\n请用Markdown格式输出。`,
      extract: `请从以下知识库内容中提取关键信息报告，包括：\n1. 高频关键词（Top 20）\n2. 核心概念与定义\n3. 重要数据与事实\n4. 行动项与建议\n\n请用Markdown格式输出。`,
    }

    const prompt = reportPrompts[reportType] || reportPrompts.summary
    const systemPrompt = `你是一个专业的知识分析师，擅长从文档中提炼关键信息并生成结构化报告。\n\n知识库内容如下：\n\n${docSummaries}`
    const messages = [{ role: 'system', content: systemPrompt }, { role: 'user', content: prompt }]

    const upstream = await chatLLM(messages, true)
    if (!upstream.body) throw new Error('No stream body')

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
    const res = await fetch(`${OPENAI_BASE_URL}/chat/completions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${OPENAI_API_KEY}` },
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

// ── Frontend ──────────────────────────────────────────────────────────────────
app.get('*', (c) => {
  return c.html(`<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>RAG 知识库问答系统</title>
<script src="https://cdn.tailwindcss.com"></script>
<link href="https://cdn.jsdelivr.net/npm/@fortawesome/fontawesome-free@6.4.0/css/all.min.css" rel="stylesheet"/>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<style>
:root {
  --bg:#f7f8fa; --sidebar-bg:#fff; --card-bg:#fff; --border:#e8eaed;
  --tp:#1a1d23; --ts:#6b7280; --tm:#9ca3af;
  --accent:#2563eb; --accent-l:#eff6ff; --accent-h:#1d4ed8;
  --green:#10b981; --green-l:#ecfdf5;
  --orange:#f59e0b; --orange-l:#fffbeb;
  --red:#ef4444; --red-l:#fef2f2;
  --purple:#8b5cf6; --purple-l:#f5f3ff;
}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:var(--bg);color:var(--tp);height:100vh;display:flex;overflow:hidden}

/* ─── Sidebar ─── */
#sidebar{width:260px;min-width:260px;background:var(--sidebar-bg);border-right:1px solid var(--border);display:flex;flex-direction:column;height:100vh}
.sb-header{padding:20px 16px 12px;border-bottom:1px solid var(--border)}
.sb-logo{display:flex;align-items:center;gap:10px;margin-bottom:4px}
.sb-logo-icon{width:32px;height:32px;background:var(--accent);border-radius:8px;display:flex;align-items:center;justify-content:center;color:#fff;font-size:14px}
.sb-logo-text{font-size:15px;font-weight:700}
.sb-sub{font-size:11px;color:var(--tm);margin-left:42px}
.stats-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px;padding:12px 14px}
.stat-card{background:var(--bg);border-radius:10px;padding:10px 12px}
.stat-val{font-size:20px;font-weight:700;line-height:1.2}
.stat-lbl{font-size:10px;color:var(--tm);text-transform:uppercase;letter-spacing:.04em;margin-top:2px}
.stat-bdg{font-size:10px;font-weight:600;margin-top:3px;display:inline-block}
.bdg-g{color:var(--green)} .bdg-o{color:var(--orange)} .bdg-p{color:var(--purple)}
.sb-section{padding:8px 14px 4px;font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.08em;color:var(--tm)}
.nav-item{display:flex;align-items:center;justify-content:space-between;padding:9px 14px;margin:1px 8px;border-radius:8px;cursor:pointer;transition:background .15s}
.nav-item:hover{background:var(--bg)}
.nav-item.active{background:var(--accent-l)}
.nav-left{display:flex;align-items:center;gap:10px}
.nav-icon{width:28px;height:28px;border-radius:7px;display:flex;align-items:center;justify-content:center;font-size:13px}
.nav-lbl{font-size:13px;font-weight:500}
.nav-sub{font-size:10px;color:var(--tm);margin-top:1px}
.nav-badge{font-size:10px;font-weight:700;padding:2px 7px;border-radius:20px}
.nb-hot{background:#fef3c7;color:#d97706}
.nb-up{background:var(--green-l);color:var(--green)}
.nb-blue{background:var(--accent-l);color:var(--accent)}
.sb-bottom{margin-top:auto;padding:12px 14px;border-top:1px solid var(--border)}

/* ─── Main ─── */
#main{flex:1;display:flex;flex-direction:column;height:100vh;overflow:hidden}
.main-header{padding:20px 28px 0}
.main-header h1{font-size:22px;font-weight:700}
.main-header p{font-size:13px;color:var(--ts);margin-top:4px;max-width:520px;line-height:1.5}
#content{flex:1;overflow:hidden;display:flex;flex-direction:column}

/* ─── Chat view ─── */
#chat-view{flex:1;display:flex;flex-direction:column;overflow:hidden}
.quick-actions{padding:16px 28px}
.gen-banner{background:var(--card-bg);border:1px solid var(--border);border-radius:12px;padding:14px 18px;display:flex;align-items:center;justify-content:space-between;margin-bottom:14px}
.gen-banner-l{display:flex;align-items:center;gap:12px}
.gen-banner-icon{width:36px;height:36px;background:var(--accent-l);border-radius:9px;display:flex;align-items:center;justify-content:center;color:var(--accent);font-size:15px}
.gen-banner-title{font-size:14px;font-weight:600}
.gen-banner-sub{font-size:12px;color:var(--ts);margin-top:2px}
.quick-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.qcard{background:var(--card-bg);border:1px solid var(--border);border-radius:12px;padding:14px 16px;cursor:pointer;transition:all .15s}
.qcard:hover{border-color:var(--accent);box-shadow:0 2px 8px rgba(37,99,235,.08)}
.qcard-icon{font-size:18px;margin-bottom:8px}
.qcard-title{font-size:13px;font-weight:600}
.qcard-sub{font-size:11px;color:var(--ts);margin-top:3px}

/* ─── Messages ─── */
.messages-area{flex:1;overflow-y:auto;padding:8px 28px 0;display:flex;flex-direction:column;gap:14px}
.msg{display:flex;gap:10px}
.msg.user{flex-direction:row-reverse}
.msg-avatar{width:32px;height:32px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:13px;flex-shrink:0;margin-top:2px}
.msg.assistant .msg-avatar{background:var(--accent);color:#fff}
.msg.user .msg-avatar{background:var(--purple);color:#fff}
.msg-bubble{max-width:72%}
.msg.user .msg-bubble{align-items:flex-end;display:flex;flex-direction:column}
.msg-content{background:var(--card-bg);border:1px solid var(--border);border-radius:12px;padding:12px 14px;font-size:13.5px;line-height:1.6;color:var(--tp)}
.msg.user .msg-content{background:var(--accent);border-color:var(--accent);color:#fff;border-radius:12px 4px 12px 12px}
.msg.assistant .msg-content{border-radius:4px 12px 12px 12px}
.msg-content p{margin-bottom:6px}
.msg-content p:last-child{margin-bottom:0}
.msg-content ul,.msg-content ol{padding-left:18px;margin:6px 0}
.msg-content li{margin-bottom:3px}
.msg-content h1,.msg-content h2,.msg-content h3{font-weight:700;margin:10px 0 6px}
.msg-content h1{font-size:16px}
.msg-content h2{font-size:14px}
.msg-content h3{font-size:13px}
.msg-content code{background:rgba(0,0,0,.06);padding:1px 5px;border-radius:4px;font-size:12px}
.msg-content pre{background:rgba(0,0,0,.04);padding:10px;border-radius:8px;overflow-x:auto;margin:6px 0}
.msg-content blockquote{border-left:3px solid var(--border);padding-left:10px;color:var(--ts);margin:6px 0}
.msg-sources{display:flex;flex-wrap:wrap;gap:5px;margin-top:7px}
.source-tag{background:var(--accent-l);color:var(--accent);font-size:11px;padding:2px 8px;border-radius:20px;font-weight:500}
.msg-time{font-size:10px;color:var(--tm);margin-top:5px;padding:0 4px}
.msg.user .msg-time{text-align:right}
.report-badge{background:var(--purple-l);color:var(--purple);font-size:11px;padding:2px 8px;border-radius:20px;font-weight:600;margin-bottom:5px;display:inline-block}
.typing-dots{display:flex;gap:4px;padding:4px 0}
.typing-dots span{width:7px;height:7px;background:var(--tm);border-radius:50%;animation:bounce 1.2s infinite}
.typing-dots span:nth-child(2){animation-delay:.2s}
.typing-dots span:nth-child(3){animation-delay:.4s}
@keyframes bounce{0%,60%,100%{transform:translateY(0)}30%{transform:translateY(-6px)}}
.thinking{display:flex;align-items:center;gap:8px;color:var(--tm);font-size:13px}

/* ─── Input area ─── */
.chat-input-area{padding:12px 28px 20px}
.chip-bar{display:flex;gap:7px;margin-bottom:10px;flex-wrap:wrap}
.chip{background:var(--card-bg);border:1px solid var(--border);border-radius:20px;padding:5px 12px;font-size:12px;color:var(--ts);cursor:pointer;transition:all .15s;display:flex;align-items:center;gap:5px}
.chip:hover{border-color:var(--accent);color:var(--accent);background:var(--accent-l)}
.input-wrapper{background:var(--card-bg);border:1.5px solid var(--border);border-radius:14px;transition:border-color .15s;overflow:hidden}
.input-wrapper:focus-within{border-color:var(--accent);box-shadow:0 0 0 3px rgba(37,99,235,.08)}

/* File preview bar */
.file-preview-bar{display:flex;flex-wrap:wrap;gap:6px;padding:10px 12px 0;min-height:0}
.file-preview-bar:empty{display:none}
.file-chip{display:flex;align-items:center;gap:6px;background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:5px 9px;font-size:12px;color:var(--tp)}
.file-chip-icon{font-size:13px}
.file-chip-name{max-width:120px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.file-chip-size{color:var(--tm);font-size:10px}
.file-chip-del{width:16px;height:16px;border:none;background:none;cursor:pointer;color:var(--tm);display:flex;align-items:center;justify-content:center;border-radius:3px;font-size:11px}
.file-chip-del:hover{background:var(--red-l);color:var(--red)}
.file-chip.processing{opacity:.6}
.file-chip.done .file-chip-icon{color:var(--green)}
.file-chip.error{border-color:var(--red-l)}
.file-chip.error .file-chip-icon{color:var(--red)}

/* Bottom action bar */
.input-actions{display:flex;align-items:flex-end;gap:8px;padding:10px 12px}
#chat-input{flex:1;border:none;outline:none;font-size:13.5px;color:var(--tp);background:transparent;resize:none;font-family:inherit;min-height:22px;max-height:100px;line-height:1.5}
#chat-input::placeholder{color:var(--tm)}
.action-btns{display:flex;align-items:center;gap:6px;flex-shrink:0}
.icon-btn{width:32px;height:32px;border:1px solid var(--border);border-radius:8px;display:flex;align-items:center;justify-content:center;cursor:pointer;background:var(--bg);color:var(--ts);font-size:13px;transition:all .15s;position:relative}
.icon-btn:hover{border-color:var(--accent);color:var(--accent);background:var(--accent-l)}
.icon-btn input[type=file]{position:absolute;inset:0;opacity:0;cursor:pointer;width:100%;height:100%}
.send-btn{width:34px;height:34px;background:var(--accent);border:none;border-radius:9px;display:flex;align-items:center;justify-content:center;color:#fff;cursor:pointer;transition:background .15s;flex-shrink:0}
.send-btn:hover{background:var(--accent-h)}
.send-btn:disabled{background:var(--border);cursor:not-allowed}
.btn-primary{background:var(--accent);color:#fff;border:none;border-radius:8px;padding:8px 16px;font-size:13px;font-weight:600;cursor:pointer;transition:background .15s;white-space:nowrap;display:flex;align-items:center;gap:6px}
.btn-primary:hover{background:var(--accent-h)}
.btn-outline{background:#fff;color:var(--tp);border:1px solid var(--border);border-radius:8px;padding:7px 14px;font-size:13px;font-weight:500;cursor:pointer;transition:all .15s;display:flex;align-items:center;gap:6px}
.btn-outline:hover{border-color:var(--accent);color:var(--accent)}

/* Report panel */
.report-panel{display:none;padding:0 28px 8px}
.report-panel.show{display:block}
.report-cards{display:flex;gap:8px}
.rcard{flex:1;background:var(--card-bg);border:1px solid var(--border);border-radius:10px;padding:12px;cursor:pointer;transition:all .15s;text-align:center}
.rcard:hover{border-color:var(--accent);box-shadow:0 2px 8px rgba(37,99,235,.08)}
.rcard.selected{border-color:var(--accent);background:var(--accent-l)}
.rcard-icon{font-size:20px;margin-bottom:6px}
.rcard-title{font-size:12px;font-weight:600}
.rcard-sub{font-size:11px;color:var(--ts);margin-top:2px}
.report-actions{display:flex;justify-content:flex-end;gap:8px;margin-top:10px}
.btn-cancel{background:var(--bg);color:var(--tp);border:1px solid var(--border);border-radius:8px;padding:7px 14px;font-size:13px;font-weight:500;cursor:pointer}

/* History modal */
.modal-overlay{position:fixed;inset:0;background:rgba(0,0,0,.4);display:flex;align-items:center;justify-content:center;z-index:1000;backdrop-filter:blur(2px)}
.modal-overlay.hidden{display:none}
.modal{background:#fff;border-radius:16px;width:580px;max-width:95vw;max-height:80vh;overflow:hidden;display:flex;flex-direction:column;box-shadow:0 20px 60px rgba(0,0,0,.15)}
.modal-header{padding:20px 24px 16px;border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between}
.modal-header h3{font-size:16px;font-weight:700}
.modal-close{width:28px;height:28px;border:none;background:var(--bg);border-radius:7px;cursor:pointer;display:flex;align-items:center;justify-content:center;color:var(--ts);font-size:13px}
.modal-body{flex:1;overflow-y:auto;padding:16px 24px}
.history-item{display:flex;gap:10px;padding:10px 0;border-bottom:1px solid var(--border)}
.history-item:last-child{border-bottom:none}
.history-role{width:24px;height:24px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:11px;flex-shrink:0;margin-top:2px}
.history-role.user{background:var(--purple);color:#fff}
.history-role.assistant{background:var(--accent);color:#fff}
.history-role.report{background:var(--purple);color:#fff}
.history-content{flex:1}
.history-text{font-size:12.5px;line-height:1.5;color:var(--tp);display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}
.history-meta{font-size:10px;color:var(--tm);margin-top:4px;display:flex;gap:8px;align-items:center}
.history-empty{text-align:center;padding:40px;color:var(--tm);font-size:13px}

/* Toast */
#toast{position:fixed;bottom:24px;right:24px;background:#1a1d23;color:#fff;padding:10px 18px;border-radius:10px;font-size:13px;z-index:9999;transform:translateY(60px);opacity:0;transition:all .3s;display:flex;align-items:center;gap:8px}
#toast.show{transform:translateY(0);opacity:1}
#toast.success i{color:var(--green)}
#toast.error i{color:var(--red)}

/* Upload progress overlay */
.upload-progress{background:var(--accent-l);border-radius:8px;padding:8px 12px;font-size:12px;color:var(--accent);display:flex;align-items:center;gap:8px;margin:0 12px 8px}
.upload-progress.hidden{display:none}

::-webkit-scrollbar{width:5px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px}
.spinner{width:16px;height:16px;border:2px solid rgba(255,255,255,.3);border-top-color:#fff;border-radius:50%;animation:spin .8s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.spinner-dark{width:14px;height:14px;border:2px solid rgba(37,99,235,.2);border-top-color:var(--accent);border-radius:50%;animation:spin .8s linear infinite}
</style>
</head>
<body>

<!-- ═══════════════ SIDEBAR ═══════════════ -->
<div id="sidebar">
  <div class="sb-header">
    <div class="sb-logo">
      <div class="sb-logo-icon"><i class="fas fa-brain"></i></div>
      <span class="sb-logo-text">RAG 知识库</span>
    </div>
    <div class="sb-sub">智能问答 · 知识管理</div>
  </div>

  <div class="stats-grid">
    <div class="stat-card">
      <div class="stat-val" id="stat-docs">0</div>
      <div class="stat-lbl">文档数量</div>
      <div class="stat-bdg bdg-g">↑ 知识库</div>
    </div>
    <div class="stat-card">
      <div class="stat-val" id="stat-chunks">0</div>
      <div class="stat-lbl">知识片段</div>
      <div class="stat-bdg bdg-o">→ 向量化</div>
    </div>
    <div class="stat-card">
      <div class="stat-val" id="stat-chats">0</div>
      <div class="stat-lbl">问答次数</div>
      <div class="stat-bdg bdg-g">↑ 累计</div>
    </div>
    <div class="stat-card">
      <div class="stat-val" id="stat-cats">0</div>
      <div class="stat-lbl">分类数量</div>
      <div class="stat-bdg bdg-p">→ 分类</div>
    </div>
  </div>

  <div class="sb-section">功能导航</div>

  <!-- 1. 新建对话 -->
  <div class="nav-item" id="nav-new" onclick="newChat()">
    <div class="nav-left">
      <div class="nav-icon" style="background:var(--accent-l);color:var(--accent)"><i class="fas fa-plus"></i></div>
      <div>
        <div class="nav-lbl">新建对话</div>
        <div class="nav-sub">开启全新问答会话</div>
      </div>
    </div>
    <div class="nav-badge nb-up">新建</div>
  </div>

  <!-- 2. 知识库管理 -->
  <div class="nav-item" id="nav-kb" onclick="openKbPanel()">
    <div class="nav-left">
      <div class="nav-icon" style="background:var(--green-l);color:var(--green)"><i class="fas fa-database"></i></div>
      <div>
        <div class="nav-lbl">知识库管理</div>
        <div class="nav-sub">查看 · 管理已上传文档</div>
      </div>
    </div>
    <div class="nav-badge nb-hot" id="nav-kb-badge">0</div>
  </div>

  <!-- 3. 对话历史 -->
  <div class="nav-item" id="nav-history" onclick="openHistory()">
    <div class="nav-left">
      <div class="nav-icon" style="background:var(--orange-l);color:var(--orange)"><i class="fas fa-history"></i></div>
      <div>
        <div class="nav-lbl">对话历史</div>
        <div class="nav-sub">查看所有历史记录</div>
      </div>
    </div>
    <div class="nav-badge" style="background:var(--orange-l);color:var(--orange)" id="nav-history-badge">0</div>
  </div>

  <div class="sb-bottom">
    <div style="font-size:11px;color:var(--tm);text-align:center">RAG System · Powered by GPT</div>
  </div>
</div>

<!-- ═══════════════ MAIN ═══════════════ -->
<div id="main">
  <div class="main-header">
    <h1>有什么想了解的？</h1>
    <p>我已接入您的知识库 —— 文档全文向量化，实时语义检索，用自然语言直接提问。</p>
  </div>

  <div id="content">
    <div id="chat-view">

      <!-- Quick actions (hidden after first chat) -->
      <div class="quick-actions" id="quick-actions">
        <div class="gen-banner">
          <div class="gen-banner-l">
            <div class="gen-banner-icon"><i class="fas fa-chart-bar"></i></div>
            <div>
              <div class="gen-banner-title">生成知识库摘要报告</div>
              <div class="gen-banner-sub">一键汇总所有文档的核心要点与知识图谱</div>
            </div>
          </div>
          <button class="btn-primary" onclick="quickAsk('请为我生成一份完整的知识库内容摘要，包括各文档的主要内容和核心要点')">
            <i class="fas fa-bolt"></i>生成摘要
          </button>
        </div>
        <div class="quick-grid">
          <div class="qcard" onclick="quickAsk('知识库中有哪些文档？请列出所有文档名称和简要介绍')">
            <div class="qcard-icon">📚</div>
            <div class="qcard-title">知识库概览</div>
            <div class="qcard-sub">查看所有已收录的文档列表</div>
          </div>
          <div class="qcard" onclick="quickAsk('请分析知识库中最重要的知识点，并按主题分类整理')">
            <div class="qcard-icon">🔍</div>
            <div class="qcard-title">核心知识点</div>
            <div class="qcard-sub">提取并整理关键知识</div>
          </div>
          <div class="qcard" onclick="quickAsk('知识库中有没有互相矛盾或重复的内容？请指出')">
            <div class="qcard-icon">⚡</div>
            <div class="qcard-title">内容分析</div>
            <div class="qcard-sub">检测重复与矛盾内容</div>
          </div>
          <div class="qcard" onclick="quickAsk('根据知识库内容，你能提出哪些改进或补充建议？')">
            <div class="qcard-icon">💡</div>
            <div class="qcard-title">优化建议</div>
            <div class="qcard-sub">获取知识库改进建议</div>
          </div>
        </div>
      </div>

      <!-- Messages -->
      <div class="messages-area" id="messages"></div>

      <!-- Report panel -->
      <div class="report-panel" id="report-panel">
        <div class="report-cards">
          <div class="rcard" id="rcard-summary" onclick="selectReport('summary')">
            <div class="rcard-icon">📋</div>
            <div class="rcard-title">综合摘要报告</div>
            <div class="rcard-sub">全库内容概述与要点</div>
          </div>
          <div class="rcard" id="rcard-analysis" onclick="selectReport('analysis')">
            <div class="rcard-icon">📊</div>
            <div class="rcard-title">深度分析报告</div>
            <div class="rcard-sub">内容覆盖度与关联分析</div>
          </div>
          <div class="rcard" id="rcard-extract" onclick="selectReport('extract')">
            <div class="rcard-icon">🔑</div>
            <div class="rcard-title">关键信息提取</div>
            <div class="rcard-sub">关键词、数据与行动项</div>
          </div>
        </div>
        <div class="report-actions">
          <button class="btn-cancel" onclick="closeReportPanel()">取消</button>
          <button class="btn-primary" id="gen-report-btn" onclick="generateReport()"><i class="fas fa-file-alt"></i>生成报告</button>
        </div>
      </div>

      <!-- Upload progress -->
      <div class="upload-progress hidden" id="upload-progress">
        <div class="spinner-dark"></div>
        <span id="upload-progress-text">正在处理文件...</span>
      </div>

      <!-- Input area -->
      <div class="chat-input-area">
        <div class="chip-bar">
          <div class="chip" onclick="quickAsk('帮我总结一下知识库的主要内容')"><i class="fas fa-chart-pie" style="color:var(--accent)"></i>内容总结</div>
          <div class="chip" onclick="quickAsk('知识库里有什么关于技术的内容？')"><i class="fas fa-trophy" style="color:var(--orange)"></i>技术检索</div>
          <div class="chip" onclick="quickAsk('请找出知识库中最常被提及的关键词')"><i class="fas fa-redo" style="color:var(--purple)"></i>高频关键词</div>
          <div class="chip" onclick="quickAsk('知识库覆盖了哪些主题领域？')"><i class="fas fa-map" style="color:var(--red)"></i>主题领域</div>
        </div>
        <div class="input-wrapper">
          <div class="file-preview-bar" id="file-preview-bar"></div>
          <div class="input-actions">
            <textarea id="chat-input" placeholder="向知识库提问，或上传文件添加到知识库..." rows="1"
              onkeydown="handleKey(event)" oninput="autoResize(this)"></textarea>
            <div class="action-btns">
              <!-- Upload files -->
              <div class="icon-btn" title="上传文件（支持 PDF、Word、Excel、图片、TXT 等）">
                <i class="fas fa-paperclip"></i>
                <input type="file" id="file-upload" multiple
                  accept=".pdf,.doc,.docx,.xls,.xlsx,.csv,.txt,.md,.png,.jpg,.jpeg,.gif,.webp,.bmp"
                  onchange="handleFilesSelected(event)"/>
              </div>
              <!-- Generate report -->
              <div class="icon-btn" title="生成报告" onclick="toggleReportPanel()" id="report-btn">
                <i class="fas fa-file-chart-line"></i>
              </div>
              <!-- Send -->
              <button class="send-btn" id="send-btn" onclick="sendMessage()"><i class="fas fa-arrow-up"></i></button>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</div>

<!-- ═══ HISTORY MODAL ═══ -->
<div class="modal-overlay hidden" id="history-modal">
  <div class="modal">
    <div class="modal-header">
      <h3><i class="fas fa-history" style="color:var(--accent);margin-right:8px"></i>对话历史</h3>
      <div style="display:flex;gap:8px;align-items:center">
        <button class="btn-outline" onclick="clearHistory()" style="padding:5px 12px;font-size:12px">
          <i class="fas fa-trash"></i>清空
        </button>
        <button class="modal-close" onclick="closeHistory()"><i class="fas fa-times"></i></button>
      </div>
    </div>
    <div class="modal-body" id="history-body"></div>
  </div>
</div>

<!-- ═══ KB PANEL MODAL ═══ -->
<div class="modal-overlay hidden" id="kb-modal">
  <div class="modal" style="width:680px">
    <div class="modal-header">
      <h3><i class="fas fa-database" style="color:var(--green);margin-right:8px"></i>知识库管理</h3>
      <button class="modal-close" onclick="closeKbPanel()"><i class="fas fa-times"></i></button>
    </div>
    <div class="modal-body" id="kb-body" style="padding:16px 20px">
      <div id="doc-grid" style="display:grid;grid-template-columns:1fr 1fr;gap:10px"></div>
    </div>
  </div>
</div>

<!-- ═══ TOAST ═══ -->
<div id="toast"><i class="fas fa-check-circle"></i><span id="toast-msg"></span></div>

<script>
// ═══════════════════════════════════════════════════════════
// State
// ═══════════════════════════════════════════════════════════
let isStreaming = false
let pendingFiles = []  // { file, name, status: 'pending'|'processing'|'done'|'error', id }
let selectedReport = 'summary'

// ═══════════════════════════════════════════════════════════
// File type helpers
// ═══════════════════════════════════════════════════════════
const FILE_ICONS = {
  pdf: {icon:'fa-file-pdf', color:'#ef4444'},
  doc: {icon:'fa-file-word', color:'#2563eb'},
  docx:{icon:'fa-file-word', color:'#2563eb'},
  xls: {icon:'fa-file-excel', color:'#10b981'},
  xlsx:{icon:'fa-file-excel', color:'#10b981'},
  csv: {icon:'fa-file-csv', color:'#10b981'},
  txt: {icon:'fa-file-alt', color:'#6b7280'},
  md:  {icon:'fa-file-alt', color:'#6b7280'},
  png: {icon:'fa-file-image', color:'#8b5cf6'},
  jpg: {icon:'fa-file-image', color:'#8b5cf6'},
  jpeg:{icon:'fa-file-image', color:'#8b5cf6'},
  gif: {icon:'fa-file-image', color:'#8b5cf6'},
  webp:{icon:'fa-file-image', color:'#8b5cf6'},
  bmp: {icon:'fa-file-image', color:'#8b5cf6'},
}
function getFileIcon(name) {
  const ext = name.split('.').pop().toLowerCase()
  return FILE_ICONS[ext] || {icon:'fa-file', color:'#9ca3af'}
}
function formatSize(bytes) {
  if (bytes < 1024) return bytes + 'B'
  if (bytes < 1024*1024) return (bytes/1024).toFixed(1) + 'KB'
  return (bytes/(1024*1024)).toFixed(1) + 'MB'
}
function getCategory(name) {
  const ext = name.split('.').pop().toLowerCase()
  if (['png','jpg','jpeg','gif','webp','bmp'].includes(ext)) return '图片资料'
  if (['xls','xlsx','csv'].includes(ext)) return '数据表格'
  if (['doc','docx'].includes(ext)) return '产品文档'
  if (ext === 'pdf') return '通用'
  return '通用'
}

// ═══════════════════════════════════════════════════════════
// File parsing (client-side text extraction)
// ═══════════════════════════════════════════════════════════
async function extractTextFromFile(file) {
  const ext = file.name.split('.').pop().toLowerCase()

  // Plain text files
  if (['txt', 'md', 'csv'].includes(ext)) {
    return new Promise((res, rej) => {
      const reader = new FileReader()
      reader.onload = e => res(e.target.result)
      reader.onerror = rej
      reader.readAsText(file)
    })
  }

  // Images — send to LLM for OCR description
  if (['png','jpg','jpeg','gif','webp','bmp'].includes(ext)) {
    return new Promise((res, rej) => {
      const reader = new FileReader()
      reader.onload = async e => {
        try {
          const base64 = e.target.result  // data:image/...;base64,...
          // Call vision API to extract text/description
          const resp = await fetch('/api/vision', {
            method: 'POST',
            headers: {'Content-Type':'application/json'},
            body: JSON.stringify({ image: base64, fileName: file.name })
          })
          const d = await resp.json()
          res(d.text || \`[图片文件: \${file.name}]\`)
        } catch(e) { res(\`[图片文件: \${file.name}]\`) }
      }
      reader.onerror = rej
      reader.readAsDataURL(file)
    })
  }

  // PDF — read as ArrayBuffer and use text extraction via API
  if (ext === 'pdf') {
    return new Promise((res, rej) => {
      const reader = new FileReader()
      reader.onload = async e => {
        try {
          const b64 = btoa(String.fromCharCode(...new Uint8Array(e.target.result)))
          const resp = await fetch('/api/parse-file', {
            method: 'POST',
            headers: {'Content-Type':'application/json'},
            body: JSON.stringify({ fileName: file.name, fileType: 'pdf', data: b64 })
          })
          const d = await resp.json()
          res(d.text || \`[PDF文件: \${file.name}，内容解析失败]\`)
        } catch(err) { res(\`[PDF文件: \${file.name}]\`) }
      }
      reader.onerror = rej
      reader.readAsArrayBuffer(file)
    })
  }

  // Word / Excel — send to server for parsing
  if (['doc','docx','xls','xlsx'].includes(ext)) {
    return new Promise((res, rej) => {
      const reader = new FileReader()
      reader.onload = async e => {
        try {
          const b64 = btoa(String.fromCharCode(...new Uint8Array(e.target.result)))
          const resp = await fetch('/api/parse-file', {
            method: 'POST',
            headers: {'Content-Type':'application/json'},
            body: JSON.stringify({ fileName: file.name, fileType: ext, data: b64 })
          })
          const d = await resp.json()
          res(d.text || \`[\${ext.toUpperCase()}文件: \${file.name}，内容已提取]\`)
        } catch(err) { res(\`[\${ext.toUpperCase()}文件: \${file.name}]\`) }
      }
      reader.onerror = rej
      reader.readAsArrayBuffer(file)
    })
  }

  return \`[文件: \${file.name}]\`
}

// ═══════════════════════════════════════════════════════════
// File selection & preview
// ═══════════════════════════════════════════════════════════
function handleFilesSelected(e) {
  const files = Array.from(e.target.files)
  e.target.value = ''
  files.forEach(f => {
    const id = 'f' + Date.now() + Math.random().toString(36).slice(2)
    pendingFiles.push({ file: f, name: f.name, size: f.size, status: 'pending', id })
  })
  renderFilePreviews()
}

function renderFilePreviews() {
  const bar = document.getElementById('file-preview-bar')
  if (!pendingFiles.length) { bar.innerHTML = ''; return }
  bar.innerHTML = pendingFiles.map(f => {
    const fi = getFileIcon(f.name)
    const statusIcon = f.status === 'processing' ? '<span class="spinner-dark" style="width:12px;height:12px"></span>'
      : f.status === 'done' ? '<i class="fas fa-check" style="color:var(--green);font-size:10px"></i>'
      : f.status === 'error' ? '<i class="fas fa-exclamation-circle" style="color:var(--red);font-size:10px"></i>'
      : ''
    return \`<div class="file-chip \${f.status}" id="chip-\${f.id}">
      <i class="fas \${fi.icon} file-chip-icon" style="color:\${fi.color}"></i>
      <span class="file-chip-name" title="\${f.name}">\${f.name}</span>
      <span class="file-chip-size">\${formatSize(f.size)}</span>
      \${statusIcon}
      \${f.status !== 'processing' ? \`<button class="file-chip-del" onclick="removeFile('\${f.id}')"><i class="fas fa-times"></i></button>\` : ''}
    </div>\`
  }).join('')
}

function removeFile(id) {
  pendingFiles = pendingFiles.filter(f => f.id !== id)
  renderFilePreviews()
}

// ═══════════════════════════════════════════════════════════
// Process & upload pending files to knowledge base
// ═══════════════════════════════════════════════════════════
async function processPendingFiles() {
  const toProcess = pendingFiles.filter(f => f.status === 'pending')
  if (!toProcess.length) return

  const progressEl = document.getElementById('upload-progress')
  const progressText = document.getElementById('upload-progress-text')
  progressEl.classList.remove('hidden')

  let done = 0
  for (const pf of toProcess) {
    pf.status = 'processing'
    renderFilePreviews()
    progressText.textContent = \`正在处理 \${pf.name} (\${done+1}/\${toProcess.length})...\`
    try {
      const text = await extractTextFromFile(pf.file)
      const resp = await fetch('/api/documents', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({
          name: pf.name,
          content: text,
          category: getCategory(pf.name),
          fileType: pf.name.split('.').pop().toLowerCase()
        })
      })
      const d = await resp.json()
      if (d.error) throw new Error(d.error)
      pf.status = 'done'
      done++
    } catch(e) {
      pf.status = 'error'
      showToast('处理失败: ' + pf.name, 'error')
    }
    renderFilePreviews()
  }

  progressEl.classList.add('hidden')
  loadStats()
  if (done > 0) showToast(\`已成功添加 \${done} 个文件到知识库\`, 'success')

  // Auto-clear done files after 3s
  setTimeout(() => {
    pendingFiles = pendingFiles.filter(f => f.status !== 'done')
    renderFilePreviews()
  }, 3000)
}

// ═══════════════════════════════════════════════════════════
// Report panel
// ═══════════════════════════════════════════════════════════
function toggleReportPanel() {
  const p = document.getElementById('report-panel')
  const isShow = p.classList.contains('show')
  p.classList.toggle('show', !isShow)
  document.getElementById('report-btn').classList.toggle('icon-btn', isShow)
  if (!isShow) selectReport('summary')
}
function closeReportPanel() {
  document.getElementById('report-panel').classList.remove('show')
}
function selectReport(type) {
  selectedReport = type
  document.querySelectorAll('.rcard').forEach(el => el.classList.remove('selected'))
  document.getElementById('rcard-' + type).classList.add('selected')
}
async function generateReport() {
  closeReportPanel()
  document.getElementById('quick-actions').style.display = 'none'
  isStreaming = true
  document.getElementById('send-btn').disabled = true

  const reportNames = {summary:'综合摘要报告', analysis:'深度分析报告', extract:'关键信息提取报告'}
  renderMsg({ role:'user', content:\`📊 生成\${reportNames[selectedReport]}\`, timestamp: new Date().toISOString() })
  addTypingIndicator('正在生成报告，请稍候...')

  try {
    const res = await fetch('/api/report', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ reportType: selectedReport })
    })
    if (!res.ok) { const e = await res.json(); throw new Error(e.error) }

    const reader = res.body.getReader()
    const dec = new TextDecoder()
    let answer = '', contentEl = null
    const msgId = 'msg-' + Date.now()

    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      for (const line of dec.decode(value).split('\\n').filter(l => l.startsWith('data:'))) {
        const payload = line.slice(5).trim()
        if (!payload) continue
        try {
          const data = JSON.parse(payload)
          if (data.type === 'start') {
            document.getElementById('typing-indicator')?.remove()
            const div = document.createElement('div')
            div.className = 'msg assistant'
            div.innerHTML = \`<div class="msg-avatar"><i class="fas fa-robot"></i></div>
              <div class="msg-bubble">
                <div class="report-badge"><i class="fas fa-file-alt" style="margin-right:4px"></i>\${reportNames[data.reportType]}</div>
                <div class="msg-content" id="content-\${msgId}"></div>
                <div class="msg-time" id="time-\${msgId}"></div>
              </div>\`
            document.getElementById('messages').appendChild(div)
            contentEl = document.getElementById('content-' + msgId)
          } else if (data.type === 'token' && contentEl) {
            answer += data.token
            contentEl.innerHTML = marked.parse ? marked.parse(answer) : answer
            document.getElementById('messages').scrollTop = 99999
          } else if (data.type === 'done') {
            const t = document.getElementById('time-' + msgId)
            if (t) t.textContent = new Date().toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit'})
            loadStats()
          }
        } catch(e) {}
      }
    }
  } catch(e) {
    document.getElementById('typing-indicator')?.remove()
    renderMsg({ role:'assistant', content:'❌ 报告生成失败: '+e.message, timestamp: new Date().toISOString() })
  }
  isStreaming = false
  document.getElementById('send-btn').disabled = false
}

// ═══════════════════════════════════════════════════════════
// Chat
// ═══════════════════════════════════════════════════════════
function handleKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage() }
}
function autoResize(el) {
  el.style.height = 'auto'
  el.style.height = Math.min(el.scrollHeight, 100) + 'px'
}
function quickAsk(q) {
  document.getElementById('chat-input').value = q
  autoResize(document.getElementById('chat-input'))
  sendMessage()
}

async function sendMessage() {
  if (isStreaming) return

  // First process any pending files
  const hasPending = pendingFiles.some(f => f.status === 'pending')
  if (hasPending) {
    await processPendingFiles()
    // If input is empty after file upload, just return
    const q = document.getElementById('chat-input').value.trim()
    if (!q) return
  }

  const input = document.getElementById('chat-input')
  const q = input.value.trim()
  if (!q) return

  isStreaming = true
  document.getElementById('send-btn').disabled = true
  input.value = ''; input.style.height = 'auto'
  document.getElementById('quick-actions').style.display = 'none'

  renderMsg({ role:'user', content: q, timestamp: new Date().toISOString() })
  addTypingIndicator()

  try {
    const res = await fetch('/api/chat', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ question: q })
    })
    if (!res.ok) { const e = await res.json(); throw new Error(e.error) }

    const reader = res.body.getReader()
    const dec = new TextDecoder()
    let answer = '', contentEl = null
    const msgId = 'msg-' + Date.now()

    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      for (const line of dec.decode(value).split('\\n').filter(l => l.startsWith('data:'))) {
        const payload = line.slice(5).trim()
        if (!payload) continue
        try {
          const data = JSON.parse(payload)
          if (data.type === 'sources') {
            document.getElementById('typing-indicator')?.remove()
            renderMsg({ role:'assistant', content:'', sources: data.sources, timestamp: new Date().toISOString(), id: msgId })
            contentEl = document.getElementById('content-' + msgId)
          } else if (data.type === 'token' && contentEl) {
            answer += data.token
            contentEl.innerHTML = marked.parse ? marked.parse(answer) : answer
            document.getElementById('messages').scrollTop = 99999
          } else if (data.type === 'done') { loadStats() }
        } catch(e) {}
      }
    }
  } catch(e) {
    document.getElementById('typing-indicator')?.remove()
    renderMsg({ role:'assistant', content:'❌ 请求失败: '+e.message, timestamp: new Date().toISOString() })
  }
  isStreaming = false
  document.getElementById('send-btn').disabled = false
  input.focus()
}

function renderMsg(msg) {
  const el = document.getElementById('messages')
  const time = new Date(msg.timestamp).toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit'})
  const isUser = msg.role === 'user'
  const div = document.createElement('div')
  div.className = 'msg ' + msg.role
  let sourcesHtml = ''
  if (msg.sources?.length) {
    sourcesHtml = '<div class="msg-sources">' + msg.sources.map(s =>
      \`<span class="source-tag"><i class="fas fa-link" style="margin-right:3px"></i>\${s}</span>\`).join('') + '</div>'
  }
  const contentHtml = isUser ? msg.content.replace(/</g,'&lt;') : (marked.parse ? marked.parse(msg.content||'') : (msg.content||''))
  div.innerHTML = \`
    <div class="msg-avatar">\${isUser ? '<i class="fas fa-user"></i>' : '<i class="fas fa-robot"></i>'}</div>
    <div class="msg-bubble">
      <div class="msg-content" id="content-\${msg.id||''}">\${contentHtml}</div>
      \${sourcesHtml}
      <div class="msg-time">\${time}</div>
    </div>\`
  el.appendChild(div)
  el.scrollTop = el.scrollHeight
  return div
}

function addTypingIndicator(text = '正在检索知识库...') {
  const el = document.getElementById('messages')
  const div = document.createElement('div')
  div.className = 'msg assistant'; div.id = 'typing-indicator'
  div.innerHTML = \`<div class="msg-avatar"><i class="fas fa-robot"></i></div>
    <div class="msg-bubble"><div class="msg-content">
      <div class="thinking"><div class="typing-dots"><span></span><span></span><span></span></div>\${text}</div>
    </div></div>\`
  el.appendChild(div); el.scrollTop = el.scrollHeight
}

// ═══════════════════════════════════════════════════════════
// History modal
// ═══════════════════════════════════════════════════════════
async function openHistory() {
  const modal = document.getElementById('history-modal')
  modal.classList.remove('hidden')
  const body = document.getElementById('history-body')
  body.innerHTML = '<div class="history-empty"><div class="spinner-dark" style="margin:0 auto 10px"></div>加载中...</div>'
  try {
    const r = await fetch('/api/chat/history')
    const history = await r.json()
    if (!history.length) {
      body.innerHTML = '<div class="history-empty"><i class="fas fa-history" style="font-size:32px;opacity:.2;display:block;margin-bottom:10px"></i>暂无对话记录</div>'
      return
    }
    body.innerHTML = [...history].reverse().map(m => {
      const isUser = m.role === 'user'
      const isReport = m.type === 'report'
      const time = new Date(m.timestamp).toLocaleString('zh-CN',{month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit'})
      const roleLabel = isUser ? '用户' : (isReport ? '报告' : 'AI')
      const roleClass = isUser ? 'user' : (isReport ? 'report' : 'assistant')
      return \`<div class="history-item">
        <div class="history-role \${roleClass}">\${isUser ? '<i class="fas fa-user"></i>' : '<i class="fas fa-robot"></i>'}</div>
        <div class="history-content">
          <div class="history-text">\${m.content.replace(/</g,'&lt;').replace(/\\n/g,' ')}</div>
          <div class="history-meta">
            <span>\${roleLabel}</span>
            <span>\${time}</span>
            \${m.sources?.length ? \`<span style="color:var(--accent)">\${m.sources.join(', ')}</span>\` : ''}
          </div>
        </div>
      </div>\`
    }).join('')
  } catch(e) { body.innerHTML = '<div class="history-empty">加载失败</div>' }
}
function closeHistory() {
  document.getElementById('history-modal').classList.add('hidden')
}
async function clearHistory() {
  if (!confirm('确定清空所有对话记录？')) return
  await fetch('/api/chat/history', { method:'DELETE' })
  document.getElementById('messages').innerHTML = ''
  document.getElementById('quick-actions').style.display = ''
  await loadStats()
  showToast('对话已清空', 'success')
  closeHistory()
}
document.getElementById('history-modal').addEventListener('click', e => {
  if (e.target.id === 'history-modal') closeHistory()
})

// ═══════════════════════════════════════════════════════════
// KB panel
// ═══════════════════════════════════════════════════════════
const FILE_ICON_CLASS = {
  pdf:'fa-file-pdf', doc:'fa-file-word', docx:'fa-file-word',
  xls:'fa-file-excel', xlsx:'fa-file-excel', csv:'fa-file-csv',
  txt:'fa-file-alt', md:'fa-file-alt',
  png:'fa-file-image', jpg:'fa-file-image', jpeg:'fa-file-image', gif:'fa-file-image', webp:'fa-file-image',
}
async function openKbPanel() {
  document.getElementById('kb-modal').classList.remove('hidden')
  await loadKbDocs()
}
function closeKbPanel() {
  document.getElementById('kb-modal').classList.add('hidden')
}
async function loadKbDocs() {
  const grid = document.getElementById('doc-grid')
  grid.innerHTML = '<div style="grid-column:1/-1;text-align:center;padding:30px;color:var(--tm)"><div class="spinner-dark" style="margin:0 auto 10px"></div>加载中...</div>'
  try {
    const r = await fetch('/api/documents')
    const docs = await r.json()
    if (!docs.length) {
      grid.innerHTML = '<div style="grid-column:1/-1;text-align:center;padding:40px;color:var(--tm)"><i class="fas fa-database" style="font-size:36px;opacity:.2;display:block;margin-bottom:10px"></i>知识库为空，请通过底部输入框上传文件</div>'
      return
    }
    grid.innerHTML = docs.map(d => {
      const ext = d.fileType || (d.name.split('.').pop().toLowerCase())
      const fi = getFileIcon(d.name)
      const date = new Date(d.createdAt).toLocaleDateString('zh-CN')
      const size = d.size > 1024 ? (d.size/1024).toFixed(1)+'KB' : d.size+'B'
      return \`<div style="background:var(--bg);border:1px solid var(--border);border-radius:10px;padding:14px;display:flex;align-items:flex-start;gap:10px">
        <div style="width:36px;height:36px;border-radius:8px;background:#fff;border:1px solid var(--border);display:flex;align-items:center;justify-content:center;flex-shrink:0">
          <i class="fas \${fi.icon}" style="color:\${fi.color};font-size:16px"></i>
        </div>
        <div style="flex:1;min-width:0">
          <div style="font-size:13px;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="\${d.name}">\${d.name}</div>
          <div style="font-size:11px;color:var(--tm);margin-top:2px">\${d.chunkCount} 片段 · \${size} · \${date}</div>
          <div style="font-size:11px;margin-top:4px;display:flex;align-items:center;gap:6px">
            <span style="background:var(--accent-l);color:var(--accent);padding:1px 7px;border-radius:20px">\${d.category}</span>
          </div>
        </div>
        <button onclick="deleteDoc('\${d.id}','\${d.name}')" style="width:26px;height:26px;border:none;background:transparent;cursor:pointer;border-radius:6px;color:var(--tm);display:flex;align-items:center;justify-content:center;font-size:12px;flex-shrink:0" 
          onmouseover="this.style.background='var(--red-l)';this.style.color='var(--red)'"
          onmouseout="this.style.background='transparent';this.style.color='var(--tm)'">
          <i class="fas fa-trash"></i>
        </button>
      </div>\`
    }).join('')
  } catch(e) { grid.innerHTML = '<div style="grid-column:1/-1;text-align:center;padding:30px;color:var(--tm)">加载失败</div>' }
}
async function deleteDoc(id, name) {
  if (!confirm('确定删除「' + name + '」？')) return
  await fetch('/api/documents/' + id, { method: 'DELETE' })
  showToast('已删除「' + name + '」', 'success')
  loadKbDocs()
  loadStats()
}
document.getElementById('kb-modal').addEventListener('click', e => {
  if (e.target.id === 'kb-modal') closeKbPanel()
})

// ═══════════════════════════════════════════════════════════
// New Chat
// ═══════════════════════════════════════════════════════════
function newChat() {
  // Clear messages in the view
  document.getElementById('messages').innerHTML = ''
  // Reset quick actions
  document.getElementById('quick-actions').style.display = ''
  // Reset input
  const input = document.getElementById('chat-input')
  input.value = ''; input.style.height = 'auto'
  // Clear pending files
  pendingFiles = []
  renderFilePreviews()
  // Close report panel
  closeReportPanel()
  // Highlight nav-new briefly
  document.getElementById('nav-new').classList.add('active')
  setTimeout(() => document.getElementById('nav-new').classList.remove('active'), 600)
  showToast('已开启新对话', 'success')
}

// ═══════════════════════════════════════════════════════════
// Stats
// ═══════════════════════════════════════════════════════════
async function loadStats() {
  try {
    const r = await fetch('/api/stats')
    const d = await r.json()
    document.getElementById('stat-docs').textContent = d.totalDocs
    document.getElementById('stat-chunks').textContent = d.totalChunks
    document.getElementById('stat-chats').textContent = d.chatCount
    document.getElementById('stat-cats').textContent = d.categories
    // Update sidebar badges
    document.getElementById('nav-kb-badge').textContent = d.totalDocs
    document.getElementById('nav-history-badge').textContent = d.chatCount
  } catch(e) {}
}

// ═══════════════════════════════════════════════════════════
// Toast
// ═══════════════════════════════════════════════════════════
function showToast(msg, type='success') {
  const t = document.getElementById('toast')
  t.querySelector('i').className = type === 'success' ? 'fas fa-check-circle' : 'fas fa-exclamation-circle'
  t.className = 'show ' + type
  document.getElementById('toast-msg').textContent = msg
  clearTimeout(t._timer)
  t._timer = setTimeout(() => t.classList.remove('show'), 3500)
}

// ═══════════════════════════════════════════════════════════
// Init
// ═══════════════════════════════════════════════════════════
loadStats()
</script>
</body>
</html>`)
})

export default app
