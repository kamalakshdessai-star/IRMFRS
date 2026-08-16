const http = require('http');
const fs = require('fs');
const path = require('path');
const { spawn } = require('child_process');

const PORT = 5000;
const processes = {};
const processRunning = {};
const logs = {
    detect: [], enroll: [], tele_bot: [], tele_watch: [], tele_pair: [], manage: []
};

function appendLog(scene, line) {
    if (!logs[scene]) logs[scene] = [];
    logs[scene].push(line);
    if (logs[scene].length > 500) logs[scene].shift();
}

function startProcess(scene, script, autoInput) {
    if (processRunning[scene]) return;

    try {
        const proc = spawn('python', ['-u', script], {
            cwd: __dirname,
            env: { ...process.env, PYTHONUNBUFFERED: '1', HEADLESS: '1' }
        });

        processes[scene] = proc;
        processRunning[scene] = true;
        appendLog(scene, `[Node Server] Started ${script} (PID ${proc.pid})`);

        if (autoInput) {
            setTimeout(() => {
                proc.stdin.write(autoInput + '\n');
            }, 600);
        }

        proc.stdout.on('data', (data) => {
            const lines = data.toString().split('\n');
            for (let line of lines) {
                if (line.trim()) appendLog(scene, line.trim());
            }
        });

        proc.stderr.on('data', (data) => {
            const lines = data.toString().split('\n');
            for (let line of lines) {
                if (line.trim()) appendLog(scene, '[ERR] ' + line.trim());
            }
        });

        proc.on('close', (code) => {
            processRunning[scene] = false;
            appendLog(scene, `[Node Server] Process ended with code ${code}`);
        });

    } catch (e) {
        appendLog(scene, `[Node Server] Error starting process: ${e.message}`);
    }
}

function stopProcess(scene) {
    const proc = processes[scene];
    if (proc) {
        proc.kill();
        processRunning[scene] = false;
        appendLog(scene, `[Node Server] Process killed.`);
    }
}

const server = http.createServer((req, res) => {
    // CORS
    res.setHeader('Access-Control-Allow-Origin', '*');
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
    res.setHeader('Access-Control-Allow-Headers', 'Content-Type');

    if (req.method === 'OPTIONS') {
        res.writeHead(204);
        res.end();
        return;
    }

    const url = new URL(req.url, `http://${req.headers.host}`);

    if (req.method === 'GET') {
        if (url.pathname === '/') {
            const file = path.join(__dirname, 'MAIN.html');
            if (fs.existsSync(file)) {
                res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
                fs.createReadStream(file).pipe(res);
            } else {
                res.writeHead(404);
                res.end('MAIN.html not found');
            }
        } else if (url.pathname === '/api/status') {
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify(processRunning));
        } else if (url.pathname === '/api/logs') {
            const scene = url.searchParams.get('scene');
            const data = logs[scene] || [];
            logs[scene] = []; // Clear after sending
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ logs: data }));
        } else if (url.pathname === '/api/db') {
            // Can't read python pickle .npy natively in Node easily.
            // Spawning python just to read it is possible, but we avoid it if python is broken.
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ db: [], error: 'Node Server: Python is needed to read pickled database.npy' }));
        } else {
            res.writeHead(404);
            res.end();
        }
    } else if (req.method === 'POST') {
        let body = '';
        req.on('data', chunk => body += chunk.toString());
        req.on('end', () => {
            const data = JSON.parse(body || '{}');

            if (url.pathname === '/api/start') {
                const { scene, cam, rtsp } = data;
                let script = '';
                let autoInput = '';
                if (scene === 'detect') {
                    script = 'combined.py';
                    autoInput = cam && cam.includes('RTSP') ? '1' : '2';
                } else if (scene === 'enroll') {
                    script = 'enroll.py';
                    autoInput = cam && cam.includes('RTSP') ? '1' : '2';
                } else if (scene === 'tele_bot') script = 'telegram_bot.py';
                else if (scene === 'tele_watch') script = 'folder_watcher.py';
                else if (scene === 'tele_pair') script = 'pairing_generator.py';

                startProcess(scene, script, autoInput);
                res.writeHead(200, { 'Content-Type': 'application/json' });
                res.end(JSON.stringify({ success: true }));

            } else if (url.pathname === '/api/stop') {
                stopProcess(data.scene);
                res.writeHead(200, { 'Content-Type': 'application/json' });
                res.end(JSON.stringify({ success: true }));
            } else {
                res.writeHead(404);
                res.end();
            }
        });
    }
});

server.listen(PORT, () => {
    console.log(`Node.js Backend Server started on http://localhost:${PORT}/`);
    console.log(`You can now view MAIN.html without using backend_server.py.`);
    console.log(`Note: The background AI scripts still require python to execute.`);
    
    // Attempt to open browser
    const start = (process.platform == 'darwin'? 'open': process.platform == 'win32'? 'start': 'xdg-open');
    require('child_process').exec(start + ' ' + `http://localhost:${PORT}/`);
});
