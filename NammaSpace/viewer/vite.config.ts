import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

const nammaLocalPlyPlugin = () => {
  const serve = (req: any, res: any, next: any) => {
    const url = (req.url || '').split('?')[0];
    if (url === '/api/save-autowalk-target' && req.method === 'POST') {
      let body = '';
      req.on('data', (c: any) => { body += c; });
      req.on('end', () => {
        try {
          JSON.parse(body);
          const pubPath = path.resolve(__dirname, 'public/venues/iitb_auditorium/autowalk_target.json');
          if (fs.existsSync(path.dirname(pubPath))) {
            fs.writeFileSync(pubPath, body, 'utf8');
          }
          const distDir = path.resolve(__dirname, 'dist/venues/iitb_auditorium');
          if (fs.existsSync(distDir)) {
            fs.writeFileSync(path.join(distDir, 'autowalk_target.json'), body, 'utf8');
          }
          res.statusCode = 200; res.setHeader('Content-Type', 'application/json'); res.end('{"ok":true}');
        } catch (e: any) { res.statusCode = 400; res.end(String(e)); }
      });
      return;
    }

    if (url === '/api/save-ar-route' && req.method === 'POST') {
      let body = '';
      req.on('data', (c: any) => { body += c; });
      req.on('end', () => {
        try {
          JSON.parse(body);
          const pubPath = path.resolve(__dirname, 'public/venues/iitb_floor/ar_route.json');
          if (fs.existsSync(path.dirname(pubPath))) {
            fs.writeFileSync(pubPath, body, 'utf8');
          }
          const distDir = path.resolve(__dirname, 'dist/venues/iitb_floor');
          if (fs.existsSync(distDir)) {
            fs.writeFileSync(path.join(distDir, 'ar_route.json'), body, 'utf8');
          }
          res.statusCode = 200; res.setHeader('Content-Type', 'application/json'); res.end('{"ok":true}');
        } catch (e: any) { res.statusCode = 400; res.end(String(e)); }
      });
      return;
    }

    const map: Record<string, string> = {
      '/local-ply/iitb_auditorium.ply': path.resolve(__dirname, 'public/venues/iitb_auditorium/scene.ply'),
      '/local-ply/iitb_floor.ply': path.resolve(__dirname, 'public/venues/iitb_floor/scene.ply'),
    };
    const fp = map[url];
    if (!fp || !fs.existsSync(fp)) return next();
    const st = fs.statSync(fp);
    res.setHeader('Content-Type', 'application/octet-stream');
    res.setHeader('Accept-Ranges', 'bytes');
    res.setHeader('Access-Control-Allow-Origin', '*');
    res.setHeader('Cache-Control', 'no-store');
    if (req.method === 'HEAD') {
      res.setHeader('Content-Length', String(st.size));
      res.statusCode = 200; res.end(); return;
    }
    const range = req.headers.range;
    if (range && range.startsWith('bytes=')) {
      const parts = range.slice(6).split('-');
      const start = parseInt(parts[0], 10) || 0;
      const end = parts[1] ? Math.min(parseInt(parts[1], 10), st.size - 1) : st.size - 1;
      res.statusCode = 206;
      res.setHeader('Content-Range', `bytes ${start}-${end}/${st.size}`);
      res.setHeader('Content-Length', String(end - start + 1));
      fs.createReadStream(fp, { start, end }).pipe(res);
      return;
    }
    res.setHeader('Content-Length', String(st.size));
    fs.createReadStream(fp).pipe(res);
  };
  return {
    name: 'namma-local-ply',
    configureServer(s: any) { s.middlewares.use(serve); },
    configurePreviewServer(s: any) { s.middlewares.use(serve); },
  };
};

export default defineConfig({
  plugins: [nammaLocalPlyPlugin()],
  server: { host: '0.0.0.0', port: 3000, allowedHosts: true },
  optimizeDeps: {
    exclude: [
      "@recast-navigation/wasm",
      "@recast-navigation/core",
      "@recast-navigation/three",
      "@recast-navigation/generators",
    ],
  },
  build: {
    target: "esnext",
  },
});