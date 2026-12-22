package cn.rally.live;

import android.annotation.SuppressLint;
import android.content.Intent;
import android.content.SharedPreferences;
import android.net.Uri;
import android.util.Base64;
import android.util.Log;
import android.view.ViewGroup;
import android.webkit.*;
import android.widget.FrameLayout;
import android.widget.Toast;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import org.json.*;

/** Local-only analysis view. Keep recent JPEGs in memory, never persist the camera feed. */
final class WatchPanel {
    private final MainActivity activity;
    private final FrameLayout host;
    private final SharedPreferences state;
    private final LinkedHashMap<Integer,byte[]> images=new LinkedHashMap<>();
    private final Map<Integer,String> events=new TreeMap<>();
    private final StringBuilder timeline=new StringBuilder();
    private final int cacheLimit=(int)Math.min(36L<<20,Runtime.getRuntime().maxMemory()/8);
    private WebView web;
    private int bytes,version;
    private long session;
    private boolean live,demo;
    private String export;

    WatchPanel(MainActivity activity, FrameLayout host) {
        this.activity=activity; this.host=host;
        state=activity.getSharedPreferences("watch2",0);
    }
    boolean hasReport() { return session!=0 || state.contains("latest"); }

    synchronized void begin(Board board,boolean demo) {
        session=System.currentTimeMillis();
        live=true; this.demo=demo;
        images.clear();events.clear();timeline.setLength(0);
        bytes=0; version++;
        board.hasReport=true; board.lastSpeed="—"; board.totalHits=0;
    }

    synchronized void record(Board board,JSONObject answer,byte[] jpeg) {
        int frame=answer.optInt("seq");
        if (timeline.length()>0) timeline.append(',');
        timeline.append('[').append(frame).append(',').append(answer.optLong("elapsed"))
            .append(',').append(answer.optInt("shot")).append(',')
            .append("ended".equals(answer.optString("phase"))?1:0).append(']');
        images.put(frame,jpeg);
        bytes+=jpeg.length;
        while (bytes>cacheLimit && !images.isEmpty())
            bytes-=images.remove(images.keySet().iterator().next()).length;
        update(board,answer.optJSONArray("events"));
    }

    private int latestFlight;
    synchronized void update(Board board,JSONArray changes) {
        if (changes==null || changes.length()==0) return;
        for (int i=0;i<changes.length();i++) {
            JSONObject e=changes.optJSONObject(i);
            if (e==null) continue;
            int id=e.optInt("id");
            events.put(id,e.toString());
            JSONObject flight=e.optJSONObject("flight");
            if (flight!=null && id>=latestFlight) {
                latestFlight=id;
                board.lastSpeed=String.format(Locale.US,"%.1f",flight.optDouble("speed_kmh"));
            }
        }
        board.totalHits=events.size();version++;
    }

    synchronized void end(Board board) {
        if (!live) return;
        live=false; version++;
        Log.i("RallyLive","Watch contacts="+events.size()+" measured="+
            events.values().stream().filter(e->e.contains("speed_kmh")).count()+" cache="+bytes);
        state.edit().putString("latest",snapshot()).apply();
        latestFlight=0;
        board.hasReport=true;
    }

    private String snapshot() {
        return "{\"id\":"+session+",\"demo\":"+demo+",\"live\":"+live+
               ",\"times\":["+timeline+"],\"events\":["+String.join(",",events.values())+"]}";
    }
    private synchronized String readState(int revision) {
        if (version==revision) return "";
        String data=session==0 ? state.getString("latest","{}") : snapshot();
        return "{\"revision\":"+version+",\"data\":"+data+"}";
    }

    private String asset(String name) throws IOException {
        ByteArrayOutputStream buffer=new ByteArrayOutputStream();
        try (InputStream in=activity.getAssets().open(name)) {
            byte[] part=new byte[8192];
            int n;
            while ((n=in.read(part))>0) buffer.write(part,0,n);
        }
        return buffer.toString("UTF-8");
    }
    private void note(String s) {
        Toast.makeText(activity,s,Toast.LENGTH_SHORT).show();
    }

    // No external pages, scripts, file:// content, remote requests or incoming intents.
    @SuppressLint({"SetJavaScriptEnabled","AddJavascriptInterface"})
    void open() {
        if (web!=null || !hasReport()) return;
        try {
            String page=asset("watch.html").replace("/* MATCH */",asset("match.js"))
                    .replace("/* RANGES */",asset("ranges.js"))
                    .replace("/* MOBILE */",asset("mobile.js"));
            WebView v=new WebView(activity);
            v.setBackgroundColor(Board.BG);
            WebSettings settings=v.getSettings();
            settings.setAllowFileAccess(false);
            settings.setAllowContentAccess(false);
            settings.setBlockNetworkLoads(true);
            settings.setJavaScriptEnabled(true);
            settings.setTextZoom(100);
            v.setWebViewClient(new WebViewClient(){
                public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) { return true; }
            });
            v.setWebChromeClient(new WebChromeClient(){
                public boolean onConsoleMessage(ConsoleMessage msg) {
                    if (msg.messageLevel()==ConsoleMessage.MessageLevel.ERROR)
                        Log.w("RallyLive","Stats line "+msg.lineNumber()+" "+msg.message());
                    return true;
                }
            });
            v.addJavascriptInterface(new Bridge(),"Phone");
            web=v;
            host.addView(v,new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT,
                                                       ViewGroup.LayoutParams.MATCH_PARENT));
            v.loadDataWithBaseURL("https://rally.invalid/",page,"text/html","UTF-8",null);
        } catch (Exception ex) { dismiss();note("观赛统计加载失败，请检查系统 WebView"); }
    }
    boolean dismiss() {
        if (web==null) return false;
        host.removeView(web);
        web.removeJavascriptInterface("Phone");
        web.destroy();web=null;
        return true;
    }

    final class Bridge {
        @JavascriptInterface public void back() { activity.runOnUiThread(WatchPanel.this::dismiss); }
        @JavascriptInterface public String read(int revision) { return readState(revision); }
        @JavascriptInterface public String restore() { return state.getString("edits",""); }
        @JavascriptInterface public void save(String json) { state.edit().putString("edits",json).apply(); }
        @JavascriptInterface public String jpeg(int id) {
            byte[] data;
            synchronized(WatchPanel.this) { data=images.get(id); }
            return data==null?"":Base64.encodeToString(data,Base64.NO_WRAP);
        }
        @JavascriptInterface public void download(String report) {
            activity.runOnUiThread(()->{
                if (live) {note("请先停止分析");return;}
                export=report;
                Intent intent=new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                    .setType("application/json").putExtra(Intent.EXTRA_TITLE,"RallyLive-"+System.currentTimeMillis()+".json");
                try { activity.startActivityForResult(intent,92); }
                catch (Exception e) { note("无法打开系统文件选择器"); }
            });
        }
    }

    void exportTo(Uri uri) {
        if (uri==null || export==null) return;
        String json=export;export=null;
        new Thread(()->{
            try (OutputStream out=activity.getContentResolver().openOutputStream(uri)) {
                out.write(json.getBytes(StandardCharsets.UTF_8));
                activity.runOnUiThread(()->note("已导出全场统计"));
            } catch(Exception e) { activity.runOnUiThread(()->note("导出失败，请重新选择位置")); }
        },"watch-export").start();
    }
}
