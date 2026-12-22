package cn.rally.live;

import android.annotation.SuppressLint;
import android.content.Context;
import android.graphics.*;
import android.hardware.camera2.*;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.ImageReader;
import android.os.*;
import android.util.*;
import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.util.Collections;

final class BackCamera {
    interface Listener {
        void cameraFrame(BackCamera camera, LiveLink.Frame image);
        void cameraError(BackCamera camera, String reason);
    }
    private final Listener listener;
    private final HandlerThread thread=new HandlerThread("rally-camera");
    private final Handler worker;
    private CameraDevice device;
    private ImageReader reader;
    private volatile boolean closed;
    private byte[] pixels;
    private boolean flip;
    private long last=-1;
    private int step;

    BackCamera(Listener listener) {
        this.listener=listener;
        thread.start();
        worker=new Handler(thread.getLooper());
    }

    @SuppressLint("MissingPermission")
    void open(Context context, int rotation) {
        CameraManager manager=(CameraManager)context.getSystemService(Context.CAMERA_SERVICE);
        try {
            for (String id:manager.getCameraIdList()) {
                CameraCharacteristics c=manager.getCameraCharacteristics(id);
                if (c.get(CameraCharacteristics.LENS_FACING)!=CameraCharacteristics.LENS_FACING_BACK) continue;
                int angle=(c.get(CameraCharacteristics.SENSOR_ORIENTATION)-rotation+360)%360;
                if (angle!=0 && angle!=180) continue;
                flip=angle==180;
                StreamConfigurationMap config=c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
                Size best=null;
                int score=Integer.MAX_VALUE;
                for (Size size:config.getOutputSizes(ImageFormat.YUV_420_888)) {
                    int w=size.getWidth(), h=size.getHeight();
                    if (w<640 || w>1920 || h<360 || h>1080 || w<=h) continue;
                    int dist=Math.abs(w-640)+Math.abs(w*9-h*16)*5;
                    if (dist<score) { best=size; score=dist; }
                }
                if (best==null) continue;
                int w=best.getWidth(),h=best.getHeight();
                step=w>=1200 && w%4==0 && h%4==0 ? 2:1;
                pixels=new byte[(w/step)*(h/step)*3/2];
                reader=ImageReader.newInstance(w,h,ImageFormat.YUV_420_888,3);
                reader.setOnImageAvailableListener(this::next,worker);
                Log.i("RallyLive","Camera "+w+"x"+h+" step="+step+" rotation="+angle);
                manager.openCamera(id,new CameraDevice.StateCallback(){
                    public void onOpened(CameraDevice cam) {
                        if (closed) { cam.close(); return; }
                        device=cam;
                        configure(c);
                    }
                    public void onDisconnected(CameraDevice cam) { cam.close(); fail(); }
                    public void onError(CameraDevice cam,int code) { cam.close(); fail(); }
                },worker);
                return;
            }
        } catch (Exception e) { Log.w("RallyLive","Camera unavailable",e); }
        fail();
    }

    private void configure(CameraCharacteristics info) {
        try {
            CaptureRequest.Builder b=device.createCaptureRequest(CameraDevice.TEMPLATE_RECORD);
            b.addTarget(reader.getSurface());
            b.set(CaptureRequest.CONTROL_AF_MODE,CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO);
            for (Range<Integer> fps:info.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)) {
                if (fps.getLower()==30 && fps.getUpper()==30) {
                    b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE,fps);
                    break;
                }
            }
            b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE,CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF);
            device.createCaptureSession(Collections.singletonList(reader.getSurface()),new CameraCaptureSession.StateCallback(){
                public void onConfigured(CameraCaptureSession session) {
                    if (closed) {session.close();return;}
                    try { session.setRepeatingRequest(b.build(),null,worker); }
                    catch (Exception e) { fail(); }
                }
                public void onConfigureFailed(CameraCaptureSession session) { fail(); }
            },worker);
        } catch (Exception e) { fail(); }
    }

    private void plane(Image.Plane plane,int w,int h,int offset,int stride) {
        ByteBuffer buf=plane.getBuffer();
        int row=plane.getRowStride()*step, col=plane.getPixelStride()*step;
        int base=buf.position();
        if (!flip && col==1 && stride==1) {
            for (int y=0;y<h;y++) {
                buf.position(base+y*row);
                buf.get(pixels,offset+y*w,w);
            }
            return;
        }
        int pos=flip?offset+(h*w-1)*stride:offset;
        int delta=flip?-stride:stride;
        for (int y=0;y<h;y++) {
            int address=base+y*row;
            for (int x=0;x<w;x++,pos+=delta,address+=col) pixels[pos]=buf.get(address);
        }
    }

    private void next(ImageReader stream) {
        if (closed) return;
        try (Image image=stream.acquireLatestImage()) {
            if (image==null) return;
            long now=SystemClock.elapsedRealtime();
            long stamp=image.getTimestamp()/1000000L;
            if (last>=0 && stamp-last<28) return;
            last=stamp;
            int w=image.getWidth()/step, h=image.getHeight()/step;
            Image.Plane[] planes=image.getPlanes();
            plane(planes[0],w,h,0,1);
            plane(planes[2],w/2,h/2,w*h,2);
            plane(planes[1],w/2,h/2,w*h+1,2);
            ByteArrayOutputStream bytes=new ByteArrayOutputStream(40000);
            if (new YuvImage(pixels,ImageFormat.NV21,w,h,null)
                    .compressToJpeg(new Rect(0,0,w,h),81,bytes)) {
                listener.cameraFrame(this,new LiveLink.Frame(stamp,now,bytes.toByteArray()));
            }
        } catch (Exception e) { if (!closed) fail(); }
    }

    private void fail() {
        if (!closed) listener.cameraError(this,"相机不可用，请检查权限或其他相机应用");
    }
    void close() {
        closed=true;
        worker.post(()->{
            if (device!=null) device.close();
            if (reader!=null) reader.close();
            thread.quitSafely();
        });
    }
}
