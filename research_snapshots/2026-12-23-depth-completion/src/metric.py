"""Same reference-camera depth and visible-point 3D tests as the previous experiment."""
import numpy as np

def errors(labels, z):
    """Inputs are np.load('truth/{scene}.npz') and N x K predicted depths in mm.
    Return the N x K maximum of axial and Euclidean errors. Empty/nonfinite
    predictions and invalid questions return infinity and must be masked out
    for gross-error counts. No transfer of labels to the predicting process.
    """
    z=np.asarray(z, dtype=np.float64)
    ref=labels['zref']
    assert z.ndim==2 and z.shape[0]==len(ref)
    ok=(z>0)&np.isfinite(z)&labels['valid'][:,None]
    result=np.full_like(z, np.inf)
    offsets=labels['offsets']
    points=labels['points']
    rays=labels['rays']
    center=labels['center']
    assert int(offsets[-1])==len(points) and len(offsets)==len(ref)+1
    # Evaluate the ragged minimum in small blocks without padding with fake points.
    step=max(1,4096//max(1,z.shape[1]))
    for i in range(0,len(ref),step):
        j=min(i+step,len(ref))
        rows=np.repeat(np.arange(i,j),np.diff(offsets[i:j+1]))
        if not len(rows):continue
        vertices=points[offsets[i]:offsets[j]]
        delta=center+np.where(ok[rows],z[rows],0.)[:,:,None]*rays[rows,None,:]-vertices[:,None]
        dist=np.linalg.norm(delta,axis=2)
        np.minimum.at(result,rows,dist)
    result=np.maximum(result,np.abs(ref[:,None]-z))
    return np.where(ok,result,np.inf)

