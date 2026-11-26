"""Choose legal goal commands that use the official five-move controller efficiently."""
import numpy as np

def steering_goal(pose,target):
    pose=np.asarray(pose,dtype=float);target=np.asarray(target,dtype=float)
    delta=target-pose[:2];distance=float(np.linalg.norm(delta))
    if distance<8:return target.tolist()
    angle=np.arctan2(delta[1],delta[0]);offsets=np.radians(np.array([-30,-20,-12,0,12,20,30]))
    # Sample points around the target let the controller choose nearby heading sequences.
    ranges=np.array([max(distance,30),30])
    headings=angle+offsets
    candidates=pose[:2]+(ranges[:,None,None]*np.stack((np.cos(headings),np.sin(headings)),1)[None]).reshape(-1,2)
    candidates=np.concatenate((target[None],candidates),0)
    positions=np.broadcast_to(pose[:2],candidates.shape).copy();yaw=np.full(len(candidates),pose[3]);path=np.zeros(len(candidates))
    for _ in range(5):
        d=candidates-positions;remaining=np.linalg.norm(d,axis=1)
        diff=(np.arctan2(d[:,1],d[:,0])-yaw+np.pi)%(2*np.pi)-np.pi
        turn=np.where(diff>np.pi/6,np.pi/6,np.where(diff< -np.pi/6,-np.pi/6,0))
        active=remaining>=5;forward=active&(turn==0)
        yaw=(yaw+turn*active+np.pi)%(2*np.pi)-np.pi
        positions+=forward[:,None]*5*np.stack((np.cos(yaw),np.sin(yaw)),1)
        path+=forward*5
    remaining=np.linalg.norm(target-positions,axis=1)
    angle_after=np.arctan2(target[1]-positions[:,1],target[0]-positions[:,0])
    heading_error=np.abs((angle_after-yaw+np.pi)%(2*np.pi)-np.pi)
    score=remaining+1.5*np.maximum(heading_error-np.pi/12,0)*(remaining>8)+.01*path
    return candidates[int(np.argmin(score))].tolist()
