import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;
import com.sun.net.httpserver.HttpServer;

import java.io.*;
import java.net.InetSocketAddress;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Executors;

public class BackendServer {

    private static final int PORT = 5000;
    private static final Map<String, Process> processes = new ConcurrentHashMap<>();
    private static final Map<String, Boolean> processRunning = new ConcurrentHashMap<>();
    private static final Map<String, StringBuilder> logs = new ConcurrentHashMap<>();

    public static void main(String[] args) throws IOException {
        // Initialize log buffers
        String[] scenes = {"detect", "enroll", "tele_bot", "tele_watch", "tele_pair", "manage"};
        for (String scene : scenes) {
            logs.put(scene, new StringBuilder());
            processRunning.put(scene, false);
        }

        HttpServer server = HttpServer.create(new InetSocketAddress(PORT), 0);

        // Serve MAIN.html
        server.createContext("/", new HttpHandler() {
            @Override
            public void handle(HttpExchange exchange) throws IOException {
                if ("/".equals(exchange.getRequestURI().getPath())) {
                    File file = new File("MAIN.html");
                    if (file.exists()) {
                        exchange.getResponseHeaders().set("Content-Type", "text/html; charset=utf-8");
                        exchange.sendResponseHeaders(200, file.length());
                        try (OutputStream os = exchange.getResponseBody();
                             FileInputStream fs = new FileInputStream(file)) {
                            byte[] buffer = new byte[8192];
                            int bytesRead;
                            while ((bytesRead = fs.read(buffer)) != -1) {
                                os.write(buffer, 0, bytesRead);
                            }
                        }
                    } else {
                        String res = "MAIN.html not found";
                        exchange.sendResponseHeaders(404, res.length());
                        try (OutputStream os = exchange.getResponseBody()) {
                            os.write(res.getBytes());
                        }
                    }
                } else {
                    exchange.sendResponseHeaders(404, -1);
                }
            }
        });

        // API Status
        server.createContext("/api/status", new HttpHandler() {
            @Override
            public void handle(HttpExchange exchange) throws IOException {
                addCorsHeaders(exchange);
                if ("OPTIONS".equalsIgnoreCase(exchange.getRequestMethod())) {
                    exchange.sendResponseHeaders(204, -1);
                    return;
                }
                StringBuilder json = new StringBuilder("{");
                for (String scene : scenes) {
                    json.append("\"").append(scene).append("\":").append(processRunning.getOrDefault(scene, false)).append(",");
                }
                if (json.length() > 1) json.setLength(json.length() - 1);
                json.append("}");

                byte[] response = json.toString().getBytes();
                exchange.getResponseHeaders().set("Content-Type", "application/json");
                exchange.sendResponseHeaders(200, response.length);
                try (OutputStream os = exchange.getResponseBody()) {
                    os.write(response);
                }
            }
        });

        // API Logs
        server.createContext("/api/logs", new HttpHandler() {
            @Override
            public void handle(HttpExchange exchange) throws IOException {
                addCorsHeaders(exchange);
                if ("OPTIONS".equalsIgnoreCase(exchange.getRequestMethod())) {
                    exchange.sendResponseHeaders(204, -1);
                    return;
                }
                String query = exchange.getRequestURI().getQuery();
                String scene = "";
                if (query != null && query.contains("scene=")) {
                    scene = query.split("scene=")[1].split("&")[0];
                }

                StringBuilder logBuffer = logs.getOrDefault(scene, new StringBuilder());
                String logData;
                synchronized (logBuffer) {
                    logData = logBuffer.toString();
                    logBuffer.setLength(0); // Clear after reading
                }

                // Simple JSON escape
                logData = logData.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\",\"");
                String json = "{\"logs\":[\"" + logData + "\"]}";
                if (logData.isEmpty()) {
                    json = "{\"logs\":[]}";
                }

                byte[] response = json.getBytes();
                exchange.getResponseHeaders().set("Content-Type", "application/json");
                exchange.sendResponseHeaders(200, response.length);
                try (OutputStream os = exchange.getResponseBody()) {
                    os.write(response);
                }
            }
        });

        // API Start
        server.createContext("/api/start", new HttpHandler() {
            @Override
            public void handle(HttpExchange exchange) throws IOException {
                addCorsHeaders(exchange);
                if ("OPTIONS".equalsIgnoreCase(exchange.getRequestMethod())) {
                    exchange.sendResponseHeaders(204, -1);
                    return;
                }
                
                String body = readString(exchange.getRequestBody());
                String scene = extractJsonValue(body, "scene");
                String cam = extractJsonValue(body, "cam");
                
                if (scene != null) {
                    String script = "";
                    String autoInput = null;
                    if ("detect".equals(scene)) {
                        script = "combined.py";
                        autoInput = cam != null && cam.contains("RTSP") ? "1\n" : "2\n";
                    } else if ("enroll".equals(scene)) {
                        script = "enroll.py";
                        autoInput = cam != null && cam.contains("RTSP") ? "1\n" : "2\n";
                    } else if ("tele_bot".equals(scene)) script = "telegram_bot.py";
                    else if ("tele_watch".equals(scene)) script = "folder_watcher.py";
                    else if ("tele_pair".equals(scene)) script = "pairing_generator.py";

                    startProcess(scene, script, autoInput);
                }

                String response = "{\"success\": true}";
                exchange.getResponseHeaders().set("Content-Type", "application/json");
                exchange.sendResponseHeaders(200, response.length());
                try (OutputStream os = exchange.getResponseBody()) {
                    os.write(response.getBytes());
                }
            }
        });

        // API Stop
        server.createContext("/api/stop", new HttpHandler() {
            @Override
            public void handle(HttpExchange exchange) throws IOException {
                addCorsHeaders(exchange);
                if ("OPTIONS".equalsIgnoreCase(exchange.getRequestMethod())) {
                    exchange.sendResponseHeaders(204, -1);
                    return;
                }
                String body = readString(exchange.getRequestBody());
                String scene = extractJsonValue(body, "scene");
                
                if (scene != null) {
                    stopProcess(scene);
                }

                String response = "{\"success\": true}";
                exchange.getResponseHeaders().set("Content-Type", "application/json");
                exchange.sendResponseHeaders(200, response.length());
                try (OutputStream os = exchange.getResponseBody()) {
                    os.write(response.getBytes());
                }
            }
        });

        // Mock DB endpoint (Since Java can't easily parse pickle files directly)
        server.createContext("/api/db", new HttpHandler() {
            @Override
            public void handle(HttpExchange exchange) throws IOException {
                addCorsHeaders(exchange);
                if ("OPTIONS".equalsIgnoreCase(exchange.getRequestMethod())) {
                    exchange.sendResponseHeaders(204, -1);
                    return;
                }
                
                // Without Python, Java cannot read numpy pickle files easily.
                // We return a mock or inform the user.
                String response = "{\"db\": [], \"error\": \"Java Server: Python is needed to read pickled database.npy\"}";
                exchange.getResponseHeaders().set("Content-Type", "application/json");
                exchange.sendResponseHeaders(200, response.length());
                try (OutputStream os = exchange.getResponseBody()) {
                    os.write(response.getBytes());
                }
            }
        });

        server.setExecutor(Executors.newCachedThreadPool());
        server.start();
        System.out.println("Java Backend Server started on http://localhost:" + PORT + "/");
        System.out.println("You can now view MAIN.html without running backend_server.py.");
        System.out.println("Note: The background AI scripts still require python to execute.");
        
        // Try opening browser
        try {
            Runtime.getRuntime().exec("rundll32 url.dll,FileProtocolHandler http://localhost:" + PORT + "/");
        } catch (Exception e) {
            // ignore
        }
    }

    private static void startProcess(String scene, String script, String autoInput) {
        if (processRunning.getOrDefault(scene, false)) return;
        
        try {
            ProcessBuilder pb = new ProcessBuilder("python", "-u", script);
            pb.redirectErrorStream(true);
            Process process = pb.start();
            processes.put(scene, process);
            processRunning.put(scene, true);
            
            appendLog(scene, "[Java Server] Started " + script);

            if (autoInput != null) {
                OutputStream os = process.getOutputStream();
                os.write(autoInput.getBytes());
                os.flush();
            }

            new Thread(() -> {
                try (BufferedReader reader = new BufferedReader(new InputStreamReader(process.getInputStream()))) {
                    String line;
                    while ((line = reader.readLine()) != null) {
                        appendLog(scene, line);
                    }
                } catch (IOException e) {
                    appendLog(scene, "[Java Server] Error reading stream: " + e.getMessage());
                } finally {
                    processRunning.put(scene, false);
                    appendLog(scene, "[Java Server] Process ended.");
                }
            }).start();
            
        } catch (IOException e) {
            appendLog(scene, "[Java Server] Failed to start process: " + e.getMessage());
        }
    }

    private static void stopProcess(String scene) {
        Process p = processes.get(scene);
        if (p != null && p.isAlive()) {
            p.destroy();
            appendLog(scene, "[Java Server] Process killed.");
        }
        processRunning.put(scene, false);
    }

    private static void appendLog(String scene, String line) {
        StringBuilder logBuffer = logs.getOrDefault(scene, new StringBuilder());
        synchronized (logBuffer) {
            logBuffer.append(line).append("\\n");
        }
    }

    private static void addCorsHeaders(HttpExchange exchange) {
        exchange.getResponseHeaders().add("Access-Control-Allow-Origin", "*");
        exchange.getResponseHeaders().add("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        exchange.getResponseHeaders().add("Access-Control-Allow-Headers", "Content-Type");
    }

    private static String extractJsonValue(String json, String key) {
        String searchKey = "\"" + key + "\":";
        int index = json.indexOf(searchKey);
        if (index == -1) return null;
        int start = index + searchKey.length();
        while (start < json.length() && (json.charAt(start) == ' ' || json.charAt(start) == '"')) {
            start++;
        }
        int end = start;
        while (end < json.length() && json.charAt(end) != '"' && json.charAt(end) != ',' && json.charAt(end) != '}') {
            end++;
        }
        return json.substring(start, end).trim();
    }

    private static String readString(InputStream is) throws IOException {
        ByteArrayOutputStream buffer = new ByteArrayOutputStream();
        int nRead;
        byte[] data = new byte[1024];
        while ((nRead = is.read(data, 0, data.length)) != -1) {
            buffer.write(data, 0, nRead);
        }
        buffer.flush();
        return new String(buffer.toByteArray());
    }
}
