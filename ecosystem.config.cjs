module.exports = {
  apps: [
    {
      name: 'rag-webapp',
      script: 'npx',
      args: 'wrangler pages dev dist --ip 0.0.0.0 --port 3000',
      cwd: '/home/user/webapp',
      env: {
        NODE_ENV: 'development',
        PORT: 3000,
        GENSPARK_TOKEN: 'S2B3WqdALDpaR1IJ3bYfaJAeqJbiok4b'
      },
      watch: false,
      instances: 1,
      exec_mode: 'fork'
    }
  ]
}
