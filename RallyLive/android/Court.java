package cn.rally.live;

import android.graphics.*;
import org.json.JSONArray;
import org.json.JSONObject;
import static cn.rally.live.Board.*;

final class Court {
    private float yaw=.94f,elevation=.54f,zoom,cx,cy;
    private double sin,cos,up,tilt;
    private final Paint paint=new Paint(Paint.ANTI_ALIAS_FLAG);
    private Canvas canvas;
    private Board view;
    private static final double X=.7625,Y=1.37,H=.1525;

    void drag(float dx,float dy) {
        yaw-=dx*.012f;
        elevation=Math.max(.1f,Math.min(1.55f,elevation+dy*.01f));
    }
    private PointF project(double x,double y,double z) {
        double lateral=x*cos+y*sin;
        double away=y*cos-x*sin;
        double k=zoom*6.7/(6.7+away*tilt-z*up);
        return new PointF(cx+(float)(k*lateral),cy-(float)(k*(away*up+z*tilt)));
    }
    private PointF point(JSONArray p) {
        return project(p.optDouble(0),p.optDouble(1),p.optDouble(2));
    }
    private void stroke(PointF a,PointF b,int color,float thick) {
        view.line(canvas,a.x,a.y,b.x,b.y,color,thick);
    }
    private void quad(PointF a,PointF b,PointF c,PointF d,int color) {
        Path path=new Path();
        path.moveTo(a.x,a.y); path.lineTo(b.x,b.y); path.lineTo(c.x,c.y); path.lineTo(d.x,d.y); path.close();
        paint.setColor(color);canvas.drawPath(path,paint);
    }
    private void surface(double z,int color) {
        quad(project(-X,-Y,z),project(X,-Y,z),project(X,Y,z),project(-X,Y,z),color);
    }
    private void table() {
        for (int i=-5;i<=5;i++) {
            stroke(project(i*.6,-3,-.76),project(i*.6,3,-.76),0x552e515d,.7f);
            stroke(project(-3,i*.6,-.76),project(3,i*.6,-.76),0x552e515d,.7f);
        }
        surface(-.76,0x66040b0f);
        for (int s:new int[]{-1,1}) for(int t:new int[]{-1,1})
            stroke(project(s*.63,t*1.14,-.76),project(s*.63,t*1.14,0),0xff41616b,3);
        surface(-.06,0xff0c4353);
        surface(0,0xff126573);
        for (int i:new int[]{-1,1}) {
            stroke(project(-X,i*Y,0),project(X,i*Y,0),0xffd0f2ee,1.4f);
            stroke(project(i*X,-Y,0),project(i*X,Y,0),0xffd0f2ee,1.4f);
        }
        stroke(project(0,-Y,0),project(0,Y,0),0xff7ebcc0,.9f);
        quad(project(-.88,0,0),project(.88,0,0),project(.88,0,H),project(-.88,0,H),0xab092939);
        for (int i=-14;i<=14;i++) stroke(project(i*.06,0,0),project(i*.06,0,H),0x886599a1,.5f);
        stroke(project(-.88,0,H),project(.88,0,H),INK,1.3f);
        for (int i:new int[]{-1,1}) stroke(project(i*.88,0,0),project(i*.88,0,H),INK,1.5f);
    }
    void paint(Board board,Canvas c,RectF r,JSONObject data) {
        canvas=c;view=board;
        cx=r.centerX();cy=r.centerY()+3;zoom=Math.min(r.width()/4.75f,(r.height()-50)/2.95f);
        sin=Math.sin(yaw);cos=Math.cos(yaw);up=Math.sin(elevation);tilt=Math.cos(elevation);
        c.save();
        c.clipRect(r.left,r.top+34,r.right,r.bottom-30);
        table();
        JSONArray trail=data==null?null:data.optJSONArray("trail");
        JSONArray hits=data==null?null:data.optJSONArray("hits");
        if (hits!=null) for (int i=0;i<hits.length();i++) {
            JSONArray a=hits.optJSONArray(i);
            PointF hit=project(a.optDouble(0),a.optDouble(1),.015);
            board.dot(c,hit.x,hit.y,5,0x60ffb563);
            board.dot(c,hit.x,hit.y,2.4f,GOLD);
        }
        boolean current=data!=null && data.optBoolean("current");
        String status=data==null?"等待分析":"等待来球";
        if (trail!=null && trail.length()>0) {
            status="暂时失去球点";
            for (int i=1;i<trail.length();i++) {
                JSONArray a=trail.optJSONArray(i-1),b=trail.optJSONArray(i);
                if (a.optInt(3)!=b.optInt(3)) continue;
                boolean gap=a.optBoolean(4)||b.optBoolean(4);
                int alpha=Math.max(25,255-(int)(data.optLong("stamp")-b.optLong(5))/5);
                int color=(alpha<<24)|(gap?0xc2afff:0x56ebbd);
                stroke(point(a),point(b),color,gap?1.3f:2.5f);
            }
            if (current) {
                JSONArray p=trail.optJSONArray(trail.length()-1);
                PointF shadow=project(p.optDouble(0),p.optDouble(1),0);
                PointF ball=point(p);
                stroke(shadow,ball,0x92ffb563,1);
                board.dot(c,shadow.x,shadow.y,3.5f,0x8808171f);
                board.dot(c,ball.x,ball.y,11,0x40ffb563);
                board.dot(c,ball.x,ball.y,5.4f,GOLD);
                board.dot(c,ball.x-1.5f,ball.y-1.5f,1.6f,INK);
                status="估高 "+Math.round(100*p.optDouble(2))+" cm";
            }
        }
        c.restore();
        board.text(c,"三维球路",r.left+14,r.top+24,15,INK,true);
        board.text(c,"单目估计",r.left+90,r.top+24,11,DIM,false);
        board.text(c,status,r.right-100,r.top+24,12,current?GOLD:DIM,true);
        float y=r.bottom-16;
        board.dot(c,r.left+17,y-3,3,GREEN);board.text(c,"球路",r.left+26,y+1,11,DIM,false);
        board.dot(c,r.left+68,y-3,3,0xffc2afff);board.text(c,"补点",r.left+77,y+1,11,DIM,false);
        board.dot(c,r.left+118,y-3,3,GOLD);board.text(c,"疑似触台",r.left+127,y+1,11,DIM,false);
        board.text(c,"拖动旋转",r.right-64,y+1,11,DIM,false);
    }
}
