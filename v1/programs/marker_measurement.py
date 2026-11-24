"""白点轮廓的独立核验：必须有包围预测点的封闭黑色标记以及包含预测点的唯一白色内孔，不取最近圆。"""
import cv2,math
import numpy as np
from pathlib import Path
def measure_marker(image,point):
    x,y=map(float,point)
    if not(0<=x<image.shape[1] and 0<=y<image.shape[0]):return {"ok":False,"reason":"模型坐标越界"}
    # 固定局部检测尺度，仅在本段预先可见的标记尺度范围内使用。
    left=max(0,int(x)-150);top=max(0,int(y)-150)
    cut=image[top:min(top+300,image.shape[0]),left:min(left+300,image.shape[1])]
    threshold,binary=cv2.threshold(cut,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    contours,hier=cv2.findContours(binary,cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE)
    if hier is None:return {"ok":False,"reason":"无封闭轮廓"}
    candidates=[]
    q=(x-left,y-top)
    for i,c in enumerate(contours):
        if hier[0,i,3]!=-1 or len(c)<5:continue
        bx,by,bw,bh=cv2.boundingRect(c)
        # 黑色贴纸在斜视时可以连到背景；白色内孔仍须完整封闭且包含模型点。
        if cv2.pointPolygonTest(c,q,False)<0:continue
        inner=[contours[j] for j in range(len(contours)) if hier[0,j,3]==i and len(contours[j])>=5 and cv2.pointPolygonTest(contours[j],q,False)>=0]
        if len(inner)!=1:continue
        cc=inner[0]
        if cv2.contourArea(cc)<=0:continue
        ellipse=cv2.fitEllipseAMS(cc)
        (cx,cy),(a,b),angle=ellipse
        if not all(math.isfinite(float(v)) for v in [cx,cy,a,b,angle]) or min(a,b)<=0:continue
        # 轮廓的归一化径向残差只作核验，不更改MoSE3的点。
        th=math.radians(angle);pts=cc[:,0,:].astype(float)-[cx,cy]
        xx=pts[:,0]*math.cos(th)+pts[:,1]*math.sin(th)
        yy=-pts[:,0]*math.sin(th)+pts[:,1]*math.cos(th)
        residual=float(np.sqrt(np.mean((np.sqrt((xx/(a/2))**2+(yy/(b/2))**2)-1)**2)))
        approx=cv2.approxPolyDP(c,0.02*cv2.arcLength(c,True),True)
        candidates.append({"ok":True,"ellipse_center_top":[float(cx+left),float(cy+top)],
             "ellipse_axes_px":[float(max(a,b)),float(min(a,b))],"ellipse_angle":float(angle),
             "ellipse_residual":residual,"verification_distance_px":math.hypot(x-cx-left,y-cy-top),
             "model_inside_white":cv2.pointPolygonTest(cc,q,False)>=0,
             "marker_contour_top":(c[:,0,:]+[left,top]).tolist(),"white_contour_top":(cc[:,0,:]+[left,top]).tolist(),
             "black_quad_top":(approx[:,0,:]+[left,top]).tolist() if len(approx)==4 and cv2.isContourConvex(approx) else None,
             "threshold":float(threshold)})
    if len(candidates)!=1:return {"ok":False,"reason":"无法唯一确认包围模型点的黑底白点结构"}
    return candidates[0]
