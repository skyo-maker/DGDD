package cn.rally.live;

import android.os.SystemClock;
import android.util.Log;
import org.json.*;
import java.io.*;
import java.net.*;
import java.util.*;
import java.util.concurrent.*;

final class LiveLink implements Runnable {
    static final class Frame {
        final long stamp, born;
        final byte[] jpeg;
        Frame(long stamp, long born, byte[] jpeg) {
            this.stamp=stamp; this.born=born; this.jpeg=jpeg;
        }
    }
    interface Listener {
        void connected(LiveLink link, JSONArray table);
        void result(LiveLink link, Frame frame, JSONObject answer, int delay);
        void finalized(LiveLink link, JSONArray changes);
        void ended(LiveLink link, String message);
    }

    private final Listener listener;
    private final Frame calibration;
    private final JSONArray corners;
    private final Socket socket = new Socket();
    private final ArrayBlockingQueue<Frame> queue = new ArrayBlockingQueue<>(1);
    private final ConcurrentMap<Integer,Frame> pending = new ConcurrentHashMap<>();
    private final List<Integer> delays = new ArrayList<>();
    private volatile boolean closed, ready, finish;
    private volatile int ack=-1, sent;
    private int visible, detected;
    private long started;

    LiveLink(Listener listener, Frame photo, JSONArray corners) {
        this.listener=listener;
        this.calibration=photo;
        this.corners=corners;
    }
    void offer(Frame frame) {
        if (!ready || closed || finish) return;
        queue.poll();
        queue.offer(frame);
    }
    void finish() { finish=true; }
    void close() {
        closed=true;
        try { socket.close(); } catch (IOException ignored) {}
    }
    private static void packet(DataOutputStream out, byte[] data) throws IOException {
        out.writeInt(data.length);
        out.write(data);
        out.flush();
    }
    private static JSONObject read(DataInputStream input) throws Exception {
        int n=input.readInt();
        if (n<=0 || n>64000) throw new IOException("packet");
        byte[] data=new byte[n];
        input.readFully(data);
        return new JSONObject(new String(data,"UTF-8"));
    }

    private void send(DataOutputStream out) {
        long lastStamp=-1;
        try {
            while (!closed) {
                Frame frame=queue.poll(40,TimeUnit.MILLISECONDS);
                if (frame==null) {
                    if (finish && queue.isEmpty()) {
                        packet(out,new byte[]{69,78,68});
                        return;
                    }
                    continue;
                }
                // Bound outstanding work even if the upstream is slower than the camera.
                if (frame.stamp<=lastStamp || sent-ack>5 ||
                    SystemClock.elapsedRealtime()-frame.born>160) continue;
                lastStamp=frame.stamp;
                int seq=sent++;
                pending.put(seq,frame);
                out.writeInt(12+frame.jpeg.length);
                out.writeInt(seq);
                out.writeLong(frame.stamp);
                out.write(frame.jpeg);
                out.flush();
            }
        } catch (Exception e) {
            try { socket.close(); } catch (IOException ignored) {}
        }
    }

    private String stats() {
        if (delays.isEmpty()) return "没有结果，请检查 USB 连接";
        ArrayList<Integer> values=new ArrayList<>(delays);
        Collections.sort(values);
        int count=values.size();
        int median=values.get(count/2), p95=values.get(count*95/100);
        long elapsed=SystemClock.elapsedRealtime()-started;
        Log.i("RallyLive","sent="+sent+" replies="+count+" uv="+detected+" xyz="+visible+
                " p50="+median+" p95="+p95+" elapsed="+elapsed);
        return "三维 "+visible+" / "+count+" 帧   ·   中位 "+median+" ms   ·   P95 "+p95+" ms";
    }

    @Override public void run() {
        String error="连接中断，请检查 USB 和电脑端隧道";
        try {
            socket.connect(new InetSocketAddress("127.0.0.1",18443),3500);
            socket.setTcpNoDelay(true);
            socket.setSoTimeout(10000);
            DataInputStream in=new DataInputStream(new BufferedInputStream(socket.getInputStream()));
            DataOutputStream out=new DataOutputStream(new BufferedOutputStream(socket.getOutputStream(),65536));
            JSONObject hello=new JSONObject().put("v",1).put("key",Pairing.KEY).put("corners",corners);
            packet(out,hello.toString().getBytes("UTF-8"));
            JSONObject service=read(in);
            if (!service.optBoolean("ready")) { error="云端正忙，请稍后重试"; return; }
            if (service.optInt("watch")<2) { error="请先启动带观赛统计的新版云服务"; return; }
            packet(out,calibration.jpeg);
            JSONObject pose=read(in);
            if (pose.has("error")) { error="标定失败，请按顺序点选四角"; return; }
            ready=true;
            started=SystemClock.elapsedRealtime();
            listener.connected(this,pose.getJSONArray("corners"));
            new Thread(()->send(out),"rally-write").start();
            while (!closed) {
                JSONObject r=read(in);
                if (r.optBoolean("final")) {
                    listener.finalized(this,r.getJSONArray("events"));
                    error=stats();
                    return;
                }
                ack=r.getInt("ack");
                if (r.has("seq")) {
                    int seq=r.getInt("seq");
                    Frame image=pending.get(seq);
                    if (image==null || image.stamp!=r.getLong("stamp")) throw new IOException("out of sync");
                    for (Integer id:pending.keySet()) if (id<ack) pending.remove(id);
                    int latency=(int)(SystemClock.elapsedRealtime()-image.born);
                    if (delays.size()<30000) delays.add(latency);
                    if (r.optBoolean("current")) visible++;
                    if (r.optJSONArray("uv")!=null) detected++;
                    listener.result(this,image,r,latency);
                } else {
                    for (Integer id:pending.keySet()) if (id<ack) pending.remove(id);
                }
            }
        } catch (Exception e) {
            if (!closed) Log.w("RallyLive","stream: "+e.getClass().getSimpleName());
        } finally {
            if (!closed) listener.ended(this,error);
            close();
        }
    }
}
