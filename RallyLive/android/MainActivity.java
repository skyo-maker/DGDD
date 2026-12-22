package cn.rally.live;

import android.Manifest;
import android.app.Activity;
import android.content.pm.PackageManager;
import android.graphics.*;
import android.os.*;
import android.view.*;
import android.widget.FrameLayout;
import org.json.*;
import java.io.*;
import java.util.*;

public class MainActivity extends Activity implements LiveLink.Listener, BackCamera.Listener {
    private Board board;
    private WatchPanel watch;
    private boolean finishing;
    private volatile BackCamera camera;
    private volatile LiveLink stream;
    private LiveLink.Frame latest;
    private volatile boolean freeze;
    private boolean demo, resumed, ask;
    private ArrayList<byte[]> sample;
    private JSONArray sampleCorners;
    private long second;
    private int count;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        getWindow().getDecorView().setSystemUiVisibility(5894);
        FrameLayout shell=new FrameLayout(this);
        shell.setBackgroundColor(Board.BG);
        board=new Board(this);
        shell.addView(board);
        watch=new WatchPanel(this,shell);
        board.hasReport=watch.hasReport();
        shell.setOnApplyWindowInsetsListener((v,insets)->{
            int left=insets.getSystemWindowInsetLeft(),right=insets.getSystemWindowInsetRight();
            DisplayCutout cut=insets.getDisplayCutout();
            if (cut!=null) {
                left=Math.max(left,cut.getSafeInsetLeft());
                right=Math.max(right,cut.getSafeInsetRight());
            }
            v.setPadding(left,insets.getSystemWindowInsetTop(),right,insets.getSystemWindowInsetBottom());
            return insets;
        });
        setContentView(shell);
        new Thread(()->{
            try {
                ArrayList<byte[]> clip=new ArrayList<>();
                try (DataInputStream in=new DataInputStream(new BufferedInputStream(getAssets().open("side.mjpg")))) {
                    while (true) {
                        int size;
                        try { size=in.readInt(); } catch(EOFException end) { break; }
                        byte[] data=new byte[size];
                        in.readFully(data);
                        clip.add(data);
                    }
                }
                BufferedReader text=new BufferedReader(new InputStreamReader(getAssets().open("side.json")));
                JSONArray points=new JSONArray(text.readLine());
                text.close();
                Bitmap cover=decode(clip.get(0));
                runOnUiThread(()->{
                    sample=clip; sampleCorners=points;
                    if (camera==null && stream==null) board.photo=cover;
                    board.invalidate();
                    if (getIntent().getBooleanExtra("sample",false) && resumed && camera==null) test();
                });
            } catch(Exception e) { runOnUiThread(()->message("样片读取失败，请重新安装")); }
        },"read-sample").start();
        message("连接 USB 后可测试样片，或打开相机拍摄");
    }

    private static Bitmap decode(byte[] jpeg) {
        return BitmapFactory.decodeByteArray(jpeg,0,jpeg.length);
    }

    private void message(String msg) { board.message=msg; board.invalidate(); }

    @Override protected void onResume() {
        super.onResume();
        resumed=true;
        if (ask) { ask=false; openCamera(); }
    }

    @Override protected void onPause() {
        resumed=false;
        if (stream!=null || camera!=null) home();
        super.onPause();
    }

    @Override public void onRequestPermissionsResult(int code,String[] permissions,int[] results) {
        super.onRequestPermissionsResult(code,permissions,results);
        if (code!=10) return;
        if (results.length==0 || results[0]!=PackageManager.PERMISSION_GRANTED) {
            message("未开启相机权限，仍可测试样片");
        } else if (resumed) openCamera();
        else ask=true;
    }

    private void openCamera() {
        if (checkSelfPermission(Manifest.permission.CAMERA)!=PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.CAMERA},10);
            return;
        }
        home();
        board.mode=Board.PREVIEW;
        board.photo=null;
        message("请固定手机，保证台面四角清晰可见");
        camera=new BackCamera(this);
        camera.open(this,getWindowManager().getDefaultDisplay().getRotation()*90);
    }

    private void disconnect() {
        LiveLink old=stream;
        stream=null;
        finishing=false;
        if (old!=null) old.close();
        watch.end(board);
    }
    private void home() {
        disconnect();
        BackCamera cam=camera;
        camera=null;
        if (cam!=null) cam.close();
        latest=null;
        freeze=false;
        demo=false;
        board.mode=Board.HOME;
        board.clear();
        if (sample!=null) board.photo=decode(sample.get(0));
        message("连接 USB 后可测试样片，或打开相机拍摄");
    }

    private void preview() {
        disconnect();
        board.clear();
        freeze=false;
        board.mode=Board.PREVIEW;
        message("保持机位固定，侧拍建议手动标定");
    }
    private void manual() {
        if (latest==null) return;
        disconnect();
        freeze=true;
        board.clear();
        board.photo=decode(latest.jpeg);
        board.mode=Board.MARK;
        board.instruction();
    }

    private void test() {
        if (sample==null) { message("样片加载中"); return; }
        home();
        demo=true;
        connect(new LiveLink.Frame(0,0,sample.get(0)),sampleCorners);
    }
    private void connect(LiveLink.Frame photo,JSONArray corners) {
        if (photo==null || stream!=null) return;
        board.clear();
        board.mode=Board.CONNECT;
        board.isDemo=demo;
        board.photo=decode(photo.jpeg);
        freeze=true;
        message("正在连接云端并标定球台…");
        stream=new LiveLink(this,photo,corners);
        new Thread(stream,"rally-read").start();
    }
    void action(String name) {
        switch (name) {
            case "观赛统计": watch.open(); break;
            case "打开相机": openCamera(); break;
            case "样片测试": case "再测一次": test(); break;
            case "返回": home(); break;
            case "标四角": case "重新标定": manual(); break;
            case "撤销":
                if (!board.marks.isEmpty()) board.marks.remove(board.marks.size()-1);
                board.instruction(); break;
            case "自动开始": connect(latest,null); break;
            case "开始分析":
                if (board.marks.size()==4) connect(latest,board.normalized());
                break;
            case "停止":
                if (stream!=null && !finishing) {
                    freeze=finishing=true;
                    message("正在收齐最后几球的统计…");
                    stream.finish();
                }
                break;
            case "取消": if (demo) home(); else preview(); break;
            case "预览": preview(); break;
        }
    }

    @Override public void cameraFrame(BackCamera origin,LiveLink.Frame frame) {
        if (camera!=origin || freeze) return;
        LiveLink current=stream;
        if (current!=null) {
            current.offer(frame);
        } else {
            Bitmap photo=decode(frame.jpeg);
            runOnUiThread(()->{
                if (camera!=origin || freeze || stream!=null) return;
                latest=frame;
                board.photo=photo;
                board.invalidate();
            });
        }
    }
    @Override public void cameraError(BackCamera origin,String error) {
        runOnUiThread(()->{ if (camera==origin) { home(); message(error); } });
    }

    @Override public void connected(LiveLink link,JSONArray corners) {
        runOnUiThread(()->{
            if (link!=stream) return;
            board.table=corners;
            board.mode=Board.LIVE;
            watch.begin(board,demo);
            second=SystemClock.elapsedRealtime(); count=0;
            message(demo?"WTT 样片  ·  原速上传，云端实时计算":"检查绿色台框，偏移时请重新标定");
            if (demo) new Thread(()->{
                long start=SystemClock.elapsedRealtime();
                for (int i=0;i<sample.size() && link==stream && !finishing;i++) {
                    long due=start+40L*i;
                    SystemClock.sleep(Math.max(0,due-SystemClock.elapsedRealtime()));
                    link.offer(new LiveLink.Frame(i*40L,due,sample.get(i)));
                }
                link.finish();
            },"demo-source").start();
            else freeze=false;
        });
    }

    @Override public void result(LiveLink link,LiveLink.Frame frame,JSONObject answer,int delay) {
        Bitmap image=decode(frame.jpeg);
        runOnUiThread(()->{
            if (link!=stream) return;
            board.photo=image;
            board.data=answer;
            watch.record(board,answer,frame.jpeg);
            board.delay=delay;
            long now=SystemClock.elapsedRealtime();
            count++;
            if (now-second>=1000) {
                board.fps=Math.round(count*1000f/(now-second));
                second=now; count=0;
            }
            board.invalidate();
        });
    }

    @Override public void finalized(LiveLink link,JSONArray changes) {
        runOnUiThread(()->{ if (link==stream) watch.update(board,changes); });
    }

    @Override public void ended(LiveLink link,String info) {
        runOnUiThread(()->{
            if (stream!=link) return;
            stream=null;
            watch.end(board);
            finishing=false;
            if (demo) board.mode=Board.DONE;
            else preview();
            message(info);
        });
    }

    @Override public void onBackPressed() {
        if (watch.dismiss()) return;
        if (board.mode==Board.HOME) super.onBackPressed();
        else home();
    }

    @Override protected void onActivityResult(int code,int result,android.content.Intent data) {
        super.onActivityResult(code,result,data);
        if (code==92 && result==RESULT_OK && data!=null) watch.exportTo(data.getData());
    }

    @Override protected void onDestroy() {
        watch.dismiss();
        super.onDestroy();
    }
}
