// SPDX-License-Identifier: AGPL-3.0-or-later
package local.trial;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import jakarta.annotation.PreDestroy;
import jakarta.servlet.*;
import jakarta.servlet.http.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.time.Duration;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.*;
import org.springframework.boot.*;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.context.ConfigurableApplicationContext;
import org.springframework.context.annotation.Bean;
import org.springframework.http.*;
import org.springframework.scheduling.annotation.*;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;
import org.springframework.web.servlet.mvc.method.annotation.StreamingResponseBody;

@SpringBootApplication
@RestController
@EnableScheduling
public class TrialChat {
    private static final Path ROOT = Path.of("").toAbsolutePath();
    private static final String PY = ROOT.resolve(".venv/Scripts/python.exe").toString();
    private static final String MODULE = "heretic.trial_chat";
    private static final List<String> BF16_KV = List.of("BF16","Q8","NVFP4");
    private final ObjectMapper json = new ObjectMapper();
    private final ConfigurableApplicationContext context;
    private final AtomicBoolean busy = new AtomicBoolean();
    private volatile Process worker;
    private record Placement(int trial, String gguf, String original, int gpuLayers, int cpuLayers, int context, String kv, String activation) {}
    private static final Placement EMPTY = new Placement(0, "", "", 0, 0, 0, "", "");
    private volatile Placement loaded = EMPTY;
    private volatile long use = System.nanoTime();
    private volatile long activity = use;
    private volatile boolean closing;

    public TrialChat(ConfigurableApplicationContext context) {this.context = context;}
    public static void main(String[] args) {SpringApplication.run(TrialChat.class, args);}

    @Bean
    Filter localOnly() {
        return (request,response,chain) -> {
            var req = (HttpServletRequest) request;
            var res = (HttpServletResponse) response;
            String host = "127.0.0.1:" + req.getLocalPort();
            String origin = req.getHeader("Origin");
            if (!host.equals(req.getHeader("Host")) ||
                (origin != null && !origin.equals("http://" + host)) ||
                ("POST".equals(req.getMethod()) && !"1".equals(req.getHeader("X-Trial-Chat")))) {
                res.sendError(403);
                return;
            }
            res.setHeader("Content-Security-Policy", "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'");
            res.setHeader("Cache-Control","no-store");
            res.setHeader("X-Content-Type-Options","nosniff");
            if (!"/api/health".equals(req.getRequestURI())) activity = System.nanoTime();
            chain.doFilter(request,response);
        };
    }

    private Process launch(String mode) throws IOException {
        var builder = new ProcessBuilder(PY,"-u","-m",MODULE,mode);
        builder.environment().put("PYTHONPATH", ROOT.resolve("src").toString());
        builder.environment().put("PYTHONUTF8","1");
        builder.environment().put("HF_HUB_OFFLINE","1");
        builder.environment().put("TRANSFORMERS_OFFLINE","1");
        builder.environment().put("HF_HOME",ROOT.resolve("cache").toString());
        return builder.redirectError(ProcessBuilder.Redirect.INHERIT).start();
    }

    @GetMapping("/api/health")
    Map<String,Object> health() {
        Process current=worker;
        Placement p=current!=null && current.isAlive() ? loaded : EMPTY;
        var result = new HashMap<String,Object>();
        result.put("project",System.getenv().getOrDefault("HERETIC_CHAT_PROJECT",""));
        result.put("gguf",p.gguf());
        result.put("original",p.original());
        result.putAll(Map.of("app","heretic-trial-chat","busy",busy.get(),"loaded",p!=EMPTY,
                      "trial",p.trial(),"gpuLayers",p.gpuLayers(),"cpuLayers",p.cpuLayers(),
                      "context",p.context(),"kv",p.kv(),"activation",p.activation()));
        return result;
    }

    @GetMapping("/api/trials")
    JsonNode catalog() throws IOException, InterruptedException {
        Process query = launch("--list");
        try {
            // The journal can grow beyond the pipe's capacity; drain it before waiting.
            String line = query.inputReader(StandardCharsets.UTF_8).readLine();
            if (!query.waitFor(10,TimeUnit.SECONDS) || line == null || query.exitValue()!=0)
                throw new IOException("Checkpoint unavailable");
            var result = ((com.fasterxml.jackson.databind.node.ObjectNode)json.readTree(line))
                .put("bf16Requests",true).put("bf16TrialRequests",true).put("originalRequests",true);
            result.set("bf16Kv",json.valueToTree(BF16_KV));
            return result;
        } finally {
            if (query.isAlive()) query.destroyForcibly();
        }
    }

    record Message(String role,String content) {}
    record Chat(int trial,String run,String thinking,List<Message> messages,Integer context,String kv,String activation,String gguf,String original) {
        Chat {
            if (gguf==null) gguf="";
            if (original==null) original="";
            if (context==null) context=16384;
            if (activation==null) activation=gguf.isEmpty()?"fp4":"auto";
            if (kv==null) kv=gguf.isEmpty() && "bf16".equals(activation) ? "BF16":"Q8";
        }
    }

    private synchronized Process engine() throws IOException {
        if (closing) throw new IOException("Closing");
        if (worker==null || !worker.isAlive()) {
            loaded=EMPTY;
            worker=launch("--worker");
        }
        return worker;
    }

    @PostMapping(value={"/api/chat","/api/load"},produces="application/x-ndjson")
    ResponseEntity<StreamingResponseBody> chat(@RequestBody Chat req, HttpServletRequest http) throws IOException {
        boolean load="/api/load".equals(http.getRequestURI());
        boolean bare=!req.original().isEmpty();
        boolean validModel=bare
            ? req.trial()==0 && req.run()==null && req.gguf().isEmpty() && req.original().matches("[a-f0-9]{32}")
            : req.gguf().isEmpty()
            ? req.trial()>0 && req.run()!=null && req.run().matches("[a-f0-9]{32}")
            : req.trial()==0 && req.gguf().matches("[a-f0-9]{32}");
        boolean bf16Trial=req.gguf().isEmpty() && "bf16".equals(req.activation());
        boolean validPrecision=bf16Trial ? BF16_KV.contains(req.kv()) :
            List.of("Q4","NVFP4","Q8","FP16").contains(req.kv()) &&
            (req.gguf().isEmpty()?List.of("fp4","q8"):List.of("auto","fp4","q8","bf16")).contains(req.activation());
        if (!validModel || !validPrecision || (bare && !bf16Trial) ||
            req.thinking()==null || !List.of("off","low","medium","high","xhigh","max").contains(req.thinking()) ||
            !List.of(16384,32768,65536,131072,163840,262144).contains(req.context()) ||
            req.messages()==null || req.messages().size()>65535 ||
            (load ? !req.messages().isEmpty() : req.messages().size()%2!=1))
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST);
        int length=0;
        for (int i=0;i<req.messages().size();i++) {
            var m=req.messages().get(i);
            if (m==null || !(i%2==0?"user":"assistant").equals(m.role()) || m.content()==null ||
                m.content().isBlank() || (length+=m.content().length())>4194304)
                throw new ResponseStatusException(HttpStatus.BAD_REQUEST);
        }
        String command=json.writeValueAsString(req);
        return ResponseEntity.ok().contentType(MediaType.parseMediaType("application/x-ndjson")).body(out -> {
            if (!busy.compareAndSet(false,true)) {
                write(out, Map.of("type","error","text","다른 요청이 진행 중입니다."));
                return;
            }
            Process current=null;
            try {
                current=engine();
                if (loaded.trial()!=req.trial() || !loaded.gguf().equals(req.gguf()) ||
                    !loaded.original().equals(req.original()) || loaded.context()!=req.context() ||
                    !loaded.kv().equals(req.kv()) || !loaded.activation().equals(req.activation()))
                    loaded=EMPTY;
                var sink=current.outputWriter(StandardCharsets.UTF_8);
                sink.write(command);
                sink.newLine();
                sink.flush();
                var reader=current.inputReader(StandardCharsets.UTF_8);
                while (true) {
                    String line=reader.readLine();
                    if (line==null) throw new EOFException();
                    JsonNode event=json.readTree(line);
                    String type=event.path("type").asText();
                    if ("done".equals(type) && !req.gguf().isEmpty())
                        ((com.fasterxml.jackson.databind.node.ObjectNode)event).put("gguf",req.gguf());
                    if ("done".equals(type) && bare)
                        ((com.fasterxml.jackson.databind.node.ObjectNode)event).put("original",req.original());
                    if (current==worker) {
                        if ("done".equals(type)) loaded=new Placement(event.path("trial").asInt(),req.gguf(),req.original(),
                            event.path("gpuLayers").asInt(), event.path("cpuLayers").asInt(),
                            event.path("context").asInt(), event.path("kv").asText(),
                            event.path("activation").asText());
                        if ("error".equals(type)) loaded=EMPTY;
                    }
                    write(out,event);
                    if ("error".equals(type) || "done".equals(type)) break;
                }
            } catch (IOException ex) {
                String message="연결이 끊겼습니다. worker.log를 확인하세요.";
                if (current!=null && !current.isAlive())
                    message="모델 작업 프로세스가 종료되었습니다 (코드 "+current.exitValue()+"). worker.log를 확인하세요.";
                System.err.println("Trial #"+req.trial()+" transport: "+ex);
                if (current!=null) discard(current);
                write(out,Map.of("type","error","text",message));
            } finally {
                activity=use=System.nanoTime();
                busy.set(false);
            }
        });
    }

    void write(OutputStream out,Object event) throws IOException {
        out.write(json.writeValueAsBytes(event));
        out.write('\n');
        out.flush();
    }

    private synchronized void discard(Process target) {
        if (target==null || target!=worker) return;
        worker=null;
        loaded=EMPTY;
        // Windows venv launchers are separate processes. Limit cancellation to
        // this worker and its own preparation/decoder descendants.
        var descendants=target.descendants().toList();
        try {
            target.getOutputStream().close();
            target.waitFor(3,TimeUnit.SECONDS);
        } catch (InterruptedException ex) {Thread.currentThread().interrupt();}
          catch (IOException ex) {System.err.println("Worker shutdown: "+ex);}
        for (int i=descendants.size()-1;i>=0;i--) {
            var child=descendants.get(i);
            if (child.isAlive()) child.destroyForcibly();
        }
        if (target.isAlive()) target.destroyForcibly();
    }

    @PostMapping("/api/unload")
    void unload() {discard(worker);}

    @PostMapping("/api/close")
    void close() {
        closing=true;
        CompletableFuture.delayedExecutor(300,TimeUnit.MILLISECONDS).execute(context::close);
    }

    @Scheduled(fixedDelay=30000)
    void expire() {
        long now=System.nanoTime();
        if (busy.get()) return;
        if (now-use>Duration.ofMinutes(5).toNanos()) discard(worker);
        if (now-activity>Duration.ofMinutes(30).toNanos()) close();
    }

    @PreDestroy
    void stop() {closing=true; discard(worker);}
}
