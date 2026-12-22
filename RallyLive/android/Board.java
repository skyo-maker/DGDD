package cn.rally.live;

import android.graphics.*;
import android.view.*;
import java.util.*;
import org.json.*;

final class Board extends View {
    static final int HOME=0,PREVIEW=1,MARK=2,CONNECT=3,LIVE=4,DONE=5;
    static final int BG=0xff08131b, CARD=0xff10232c, INK=0xfff1f7f6, DIM=0xff9db7be,
            GREEN=0xff56ebbd, GOLD=0xffffb563, GRID=0xff213843;
    private final MainActivity owner;
    private final Paint pen=new Paint(Paint.ANTI_ALIAS_FLAG|Paint.FILTER_BITMAP_FLAG);
    private final Map<String,RectF> buttons=new LinkedHashMap<>();
    private final RectF left=new RectF(), right=new RectF(), image=new RectF();
    private final Court court=new Court();
    final ArrayList<PointF> marks=new ArrayList<>();
    private float scale, width, height;
    private float touchX,touchY;
    private boolean turning;
    int mode=HOME,delay,fps;
    String message="";
    boolean isDemo;
    boolean hasReport;
    String lastSpeed="—";
    int totalHits;
    Bitmap photo;
    JSONObject data;
    JSONArray table;

    Board(MainActivity activity) {
        super(activity);
        owner=activity;
        setBackgroundColor(BG);
        setFocusable(true);
    }

    void clear() {
        marks.clear(); table=null; data=null; delay=fps=0; isDemo=false;
    }
    void instruction() {
        String[] tips={"① 近端左角","② 近端右角","③ 远端右角","④ 远端左角","检查四角顺序，确认后开始"};
        message=marks.size()==4?tips[4]:"点击"+tips[marks.size()]+"   ·   前两点在同一条短边";
        invalidate();
    }
    JSONArray normalized() {
        JSONArray points=new JSONArray();
        for (PointF p:marks) points.put(new JSONArray().put((Object)p.x).put((Object)p.y));
        return points;
    }
    void color(int color) { pen.setStyle(Paint.Style.FILL);pen.setColor(color); }
    void box(Canvas c,RectF r,float radius,int color) {
        color(color); c.drawRoundRect(r,radius,radius,pen);
    }
    void line(Canvas c,float x,float y,float x2,float y2,int color,float size) {
        color(color);pen.setStrokeWidth(size);c.drawLine(x,y,x2,y2,pen);
    }
    void dot(Canvas c,float x,float y,float radius,int color) {
        color(color); c.drawCircle(x,y,radius,pen);
    }
    void text(Canvas c,String text,float x,float y,float size,int color,boolean bold) {
        color(color);
        pen.setTypeface(bold?Typeface.DEFAULT_BOLD:Typeface.DEFAULT);
        pen.setTextSize(size);
        c.drawText(text,x,y,pen);
    }
    void centered(Canvas c,String msg,float x,float y,float size,int color) {
        pen.setTypeface(Typeface.DEFAULT_BOLD);
        pen.setTextSize(size);
        text(c,msg,x-pen.measureText(msg)/2,y,size,color,true);
    }
    void button(Canvas c,float edge,String label,boolean primary) {
        float w=label.length()>=4?100:68;
        RectF rect=new RectF(edge-w,height-48,edge,height-10);
        buttons.put(label,rect);
        box(c,rect,10,primary?GREEN:0xff1d3641);
        centered(c,label,rect.centerX(),rect.centerY()+5,14,primary?BG:INK);
    }

    @Override protected void onDraw(Canvas c) {
        super.onDraw(c);
        if (getHeight()<1 || getWidth()<1) return;
        scale=Math.min(getWidth()/760f,getHeight()/350f);
        width=getWidth()/scale; height=getHeight()/scale;
        c.scale(scale,scale);
        buttons.clear();
        float split=width*.515f;
        left.set(16,52,split-5,height-59);
        right.set(split+5,52,width-16,height-59);
        if (mode==MARK) left.right=width-16;
        header(c);
        if (mode!=MARK) {
            box(c,right,14,CARD);
            court.paint(this,c,right,data);
        }
        picture(c);
        controls(c);
    }
    private void header(Canvas c) {
        Path mark=new Path();
        mark.moveTo(18,33); mark.quadTo(28,5,38,33); mark.quadTo(45,19,51,24);
        color(GREEN);pen.setStyle(Paint.Style.STROKE);pen.setStrokeWidth(3);
        c.drawPath(mark,pen); dot(c,51,23,4,GOLD);
        text(c,"弧线",62,34,21,INK,true);
        text(c,"LIVE",114,33,14,GREEN,true);
        line(c,165,17,165,37,GRID,1);
        String[] names={"准备就绪","相机预览","四角标定","正在连接",isDemo?"样片分析":"实时分析","测试结束"};
        dot(c,182,27,3,mode==LIVE?GREEN:GOLD);
        text(c,names[mode],192,32,13,INK,true);
        if (hasReport && mode!=MARK && mode!=CONNECT) {
            RectF report=new RectF(width-119,8,width-16,45);
            buttons.put("观赛统计",report);
            box(c,report,10,0xff16473e);
            for (int i=0;i<3;i++)
                line(c,report.left+14+i*5,32,report.left+14+i*5,25-i*4,GREEN,3);
            text(c,"观赛统计",report.left+35,31,13,GREEN,true);
        }
        if (mode==LIVE || mode==DONE) {
            text(c,"最近段速",width-484,31,11,DIM,false);
            text(c,lastSpeed+" km/h",width-428,33,15,GOLD,true);
            text(c,totalHits+" 次触台",width-320,32,12,INK,true);
            text(c,(fps>0?fps+"":"—")+" fps",width-252,32,13,DIM,true);
            text(c,(delay>0?delay+"":"—")+" ms",width-193,32,13,delay>300?GOLD:GREEN,true);
        } else text(c,"USB   /   云端推理",width-(hasReport?251:135),32,13,DIM,false);
    }
    private void picture(Canvas c) {
        box(c,left,14,0xff050d13);
        image.setEmpty();
        if (photo==null) {
            centered(c,"正在读取画面…",left.centerX(),left.centerY(),14,DIM);
            return;
        }
        c.save();
        Path frame=new Path();
        frame.addRoundRect(left,14,14,Path.Direction.CW);
        c.clipPath(frame);
        float factor=Math.min(left.width()/photo.getWidth(),left.height()/photo.getHeight());
        float w=factor*photo.getWidth(),h=factor*photo.getHeight();
        image.set(left.centerX()-w/2,left.centerY()-h/2,left.centerX()+w/2,left.centerY()+h/2);
        color(INK);
        c.drawBitmap(photo,null,image,pen);
        if (mode==MARK) {
            for (int i=0;i<marks.size();i++) {
                PointF p=marks.get(i);
                float x=image.left+w*p.x,y=image.top+h*p.y;
                if (i>0 || marks.size()==4) {
                    PointF prev=marks.get((i+marks.size()-1)%marks.size());
                    line(c,x,y,image.left+w*prev.x,image.top+h*prev.y,GREEN,1.5f);
                }
                dot(c,x,y,5,BG);dot(c,x,y,3,GREEN);
                dot(c,x,y-17,8,BG); centered(c,""+(i+1),x,y-13,11,INK);
            }
        } else {
            if (table!=null) {
                for (int i=0;i<4;i++) {
                    JSONArray a=table.optJSONArray(i),b=table.optJSONArray((i+1)%4);
                    float x=image.left+(float)a.optDouble(0)*factor,y=image.top+(float)a.optDouble(1)*factor;
                    line(c,x,y,image.left+(float)b.optDouble(0)*factor,image.top+(float)b.optDouble(1)*factor,0xc056ebbd,1.25f);
                    dot(c,x,y,2.6f,GREEN);
                }
            }
            JSONArray ball=data==null?null:data.optJSONArray("uv");
            if (ball!=null) {
                float x=image.left+(float)ball.optDouble(0)*factor;
                float y=image.top+(float)ball.optDouble(1)*factor;
                color(GOLD);pen.setStyle(Paint.Style.STROKE);pen.setStrokeWidth(1.6f);
                c.drawCircle(x,y,8,pen);
            }
            String title=mode==HOME?"WTT  ·  测试样片":isDemo?"WTT  ·  同步原画":mode==PREVIEW?"后置相机  ·  本地预览":"后置相机  ·  同步原画";
            float end=title.startsWith("后")?153:125;
            box(c,new RectF(left.left+9,left.top+9,left.left+end,left.top+33),6,0xd008131b);
            text(c,title,left.left+18,left.top+25,11,INK,true);
        }
        c.restore();
    }

    private void controls(Canvas c) {
        float edge=width-16;
        if (mode==HOME || mode==DONE) {
            button(c,edge,"打开相机",true);
            button(c,edge-110,mode==HOME?"样片测试":"再测一次",false);
        } else if (mode==PREVIEW) {
            button(c,edge,"自动开始",true); button(c,edge-110,"标四角",false); button(c,edge-188,"返回",false);
        } else if (mode==MARK) {
            if (marks.size()==4) button(c,edge,"开始分析",true);
            button(c,edge-110,"撤销",false); button(c,edge-188,"预览",false);
        } else {
            button(c,edge,mode==CONNECT?"取消":"停止",true);
            if (mode==LIVE && !isDemo) button(c,edge-78,"重新标定",false);
        }
        text(c,message,19,height-24,13,INK,false);
    }

    @Override public boolean onTouchEvent(MotionEvent e) {
        if (scale<=0) return true;
        float x=e.getX()/scale,y=e.getY()/scale;
        if (e.getActionMasked()==MotionEvent.ACTION_DOWN) {
            touchX=x;touchY=y;turning=mode!=MARK && right.contains(x,y);
        } else if (e.getActionMasked()==MotionEvent.ACTION_MOVE && turning) {
            court.drag(x-touchX,y-touchY);
            touchX=x;touchY=y;invalidate();
        } else if (e.getActionMasked()==MotionEvent.ACTION_UP && !turning) {
            for (Map.Entry<String,RectF> b:buttons.entrySet()) {
                if (b.getValue().contains(x,y) && b.getValue().contains(touchX,touchY)) {
                    owner.action(b.getKey()); return true;
                }
            }
            if (mode==MARK && image.contains(x,y) && marks.size()<4) {
                marks.add(new PointF((x-image.left)/image.width(),(y-image.top)/image.height()));
                instruction();
            }
        }
        return true;
    }
}
