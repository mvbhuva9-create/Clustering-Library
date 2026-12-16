from __future__ import annotations

from collections import deque
import numpy as np

DATA_PATH = "data.npz"


def _load(path: str = DATA_PATH):
    return np.load(path, allow_pickle=True)


# -----------------------------------------------------------------------------
# Input helpers used by the autograder / students for local testing
# -----------------------------------------------------------------------------
def get_task1_inputs(): d = _load(); return d['query'], d['reference']
def get_task2_inputs(): d = _load(); return d['X_small'], d['C_small']
def get_task3_inputs(): d = _load(); return d['X_small'], np.eye(3, dtype=int)[d['labels_small'].astype(int)], 3
def get_task4_inputs(): d = _load(); return d['X_small'], d['C_small'], d['labels_small']
def get_task5_inputs(): d = _load(); return d['X_small'], 3, 7
def get_task6_inputs(): d = _load(); return d['X_blobs'], d['C_small'], d['batch_idx'], np.ones(3, int)
def get_task7_inputs(): d = _load(); return d['X_small'], d['labels_small'], 0, 1
def get_task8_inputs(): d = _load(); return d['X_small'], d['labels_small'], 0, 1
def get_task9_inputs(): d = _load(); return d['X_small'], d['labels_small'], 0, 1
def get_task10_inputs(): return 1.2, 2.5, 3.0, 4, 6, 5, 'average'
def get_task11_inputs(): d = _load(); return d['merge_distances'], 2.0
def get_task12_inputs(): d = _load(); return d['X_small'], d['labels_small']
def get_task13_inputs(): d = _load(); return d['contingency']
def get_task14_inputs(): d = _load(); return d['contingency']
def get_task15_inputs(): d = _load(); return d['labels_small'], np.array([1,1,1,0,0,2,2,2,2,0])
def get_task16_inputs(): d = _load(); return d['X_small'], float(d['eps']), int(d['min_pts'])
def get_task17_inputs(): d = _load(); return d['X_high'], 2
def get_task18_inputs(): d = _load(); return d['X_small'][:6]
def get_task19_inputs(): d = _load(); return d['X_blobs'], 3
def get_task20_inputs(): d = _load(); return d['X_blobs'], 3, 40
def get_task21_inputs(): d = _load(); return d['X_small'], 3, 'average'
def get_task22_inputs(): d = _load(); return d['X_moons'], .20, 5
def get_task23_inputs(): d = _load(); return d['X_blobs'], 3, .80
def get_task24_inputs():
    d = _load()
    return d['synth_blobs_X'], d['synth_blobs_y'], 3, .55, 5, .65


def get_laboratory_dataset_names():
    return ['synth_blobs','synth_aniso','synth_unequal','synth_moons','synth_circles','synth_noise','synth_highdim','iris','wine','penguins','wholesale','digits','scale_500','scale_2000','scale_6000']


def get_laboratory_dataset(name: str):
    d = _load(); key = str(name).strip().lower()
    if key not in get_laboratory_dataset_names(): raise ValueError(f"unknown dataset {name!r}")
    return d[f'{key}_X'], d[f'{key}_y']


def available_datasets(): return get_laboratory_dataset_names()
def load_dataset(name: str): return get_laboratory_dataset(name)


# -----------------------------------------------------------------------------
# Part I: foundational components
# -----------------------------------------------------------------------------
def calculate_squared_euclidean_distance(x_q: np.ndarray, x_r: np.ndarray) -> float:
    # TODO Task 1
    # print(x_q)
    # print(x_r)
    x=np.linalg.norm(x_q-x_r)**2
    return x


def build_assignment_indicator_matrix(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    # TODO Task 2
    # print(X)
    # print(C)
    # This is the easy method (not numpy method)
    # ans=[]
    # for x in X:
    #     m=np.inf
    #     idx=-1
    #     for i in range(len(C)):
    #         c=C[i]
    #         if(np.linalg.norm(x-c)<m):
    #             m=np.linalg.norm(x-c)
    #             idx=i
    #     arr=np.zeros(len(C))
    #     arr[idx]=1
    #     ans.append(arr)
    # return np.array(ans)
    diff=np.linalg.norm(X[:,None,:]-C[None,:,:],axis=2)
    mask=np.argmin(diff,axis=1)
    # print(diff)
    # print(mask)
    ans=np.zeros((len(X),len(C)))
    ans[np.arange(len(X)),mask]=1
    # Extra learning: the below thing is same as my ans var
    # print(np.eye(len(C))[mask])
    return np.asarray(ans,dtype=int)



def update_cluster_centroids(X: np.ndarray, assignments: np.ndarray, K: int) -> np.ndarray:
    # TODO Task 3
    # print(X)
    # print(assignments)
    # print(K)
    C=[]
    for i in range(K):
        # arr=np.zeros(K)
        # arr[i]=1
        # print(arr)
        # print(np.asarray(assignments[:,i],dtype=bool))
        try:
            X_i=X[np.asarray(assignments[:,i],dtype=bool)]
        except:
            X_i=X[assignments==i]
        # print(X_i)
        if (len(X_i)):
            C.append(np.mean(X_i,axis=0))
        else:
            C.append(np.mean(X,axis=0))
    return np.asarray(C)


def compute_kmeans_distortion(X: np.ndarray, C: np.ndarray, labels: np.ndarray) -> float:
    # TODO Task 4
    # print(X)
    # print(C)
    # print(labels)
    j=0
    for i in range(len(C)):
        X_i=X[labels==i]
        X_i=X_i-C[i]
        # print(X_i)
        j+=np.linalg.norm(X_i)**2
    return np.linalg.norm(X-C[labels])**2


def initialize_kmeans_plus_plus(X: np.ndarray, K: int, seed: int = 42) -> np.ndarray:
    # TODO Task 5
    rng=np.random.default_rng(seed)
    idx=rng.integers(0,len(X))
    print(X)
    # print(idx)
    # print(np.shape(X))
    C=[]
    C.append(X[idx])
    # print(X[:,None,:])
    # print(np.shape(C))
    for _ in range(K-1):
        C_arr=np.array(C)
        # print(C)
        diff=np.linalg.norm((X[:,None,:]-C_arr[None,:,:]),axis=2)
        # print(diff)
        centroid_min_dist=np.argmin(diff,axis=1)
        # print(centroid_min_dist)
        # Extra: if i did vals=np.min(diff,axis=1) and i skip the prev and next line, i get the same ans
        # so yes
        vals=diff[np.arange(len(X)),centroid_min_dist]
        probs=vals/np.sum(vals)
        # print(probs)
        idx=rng.choice(len(X),p=probs)
        # print(vals)
        C.append(X[idx])
    return np.asarray(C,dtype=float)


def mini_batch_centroid_update(X: np.ndarray, C: np.ndarray, batch_indices: np.ndarray, counts: np.ndarray) -> tuple:
    # TODO Task 6
    # batch_indices are indexes in X and doing X[batch_indices] gives me the ones i need to worry about
    # print(X[batch_indices])
    # print(C)
    # print(batch_indices)
    # print(counts)
    C_copy=C.copy()
    counts_copy=counts.copy()
    x=X[batch_indices]
    for point in x:
        # Note: I had to make [point] as the array because it needs to be 2d for the diff step. point was just 1d before
        point=np.array([point])
        diff=np.linalg.norm(point[:,None,:]-C_copy[None,:,:],axis=2)
        # print(diff)
        centroid_idx=np.argmin(diff)
        counts_copy[centroid_idx]+=1
        C_copy[centroid_idx]=C_copy[centroid_idx]+(point-C_copy[centroid_idx])/counts_copy[centroid_idx]
    return C_copy,counts_copy






def compute_single_linkage_distance(X: np.ndarray, labels: np.ndarray, a: int, b: int) -> float:
    # TODO Task 7
    # print(X)
    # print(labels)
    # print(a)
    # print(b)
    X_a=X[labels==a]
    X_b=X[labels==b]
    diff=np.linalg.norm(X_a[:,None,:]-X_b[None,:,:],axis=2)
    # print(diff)
    return np.min(diff)


def compute_complete_linkage_distance(X: np.ndarray, labels: np.ndarray, a: int, b: int) -> float:
    # TODO Task 8
    X_a=X[labels==a]
    X_b=X[labels==b]
    diff=np.linalg.norm(X_a[:,None,:]-X_b[None,:,:],axis=2)
    # print(diff)
    return np.max(diff)


def compute_average_linkage_distance(X: np.ndarray, labels: np.ndarray, a: int, b: int) -> float:
    # TODO Task 9
    X_a=X[labels==a]
    X_b=X[labels==b]
    diff=np.linalg.norm(X_a[:,None,:]-X_b[None,:,:],axis=2)
    # print(diff)
    return np.average(diff)


def lance_williams_update(d_ac: float, d_bc: float, d_ab: float,
                          n_a: int, n_b: int, n_c: int, linkage: str) -> float:
    """Return the updated dissimilarity as a float without printing.

    Ward inputs/output are squared dissimilarities; see the task coefficients."""
    # TODO Task 10
    if d_ac==np.inf or d_bc==np.inf or d_ab==np.inf:
        return np.inf
    if linkage=="single":
        return 1/2*d_ac + 1/2*d_bc -1/2*abs(d_ac-d_bc)
    elif linkage=="complete":
        return 1/2*d_ac + 1/2*d_bc +1/2*abs(d_ac-d_bc)
    elif linkage=="average":
        return n_a/(n_a+n_b)*d_ac+n_b/(n_a+n_b)*d_bc
    elif linkage=="ward":
        T=n_a+n_b+n_c
        return (T-n_b)/T*d_ac+(T-n_a)/T*d_bc-(n_c)/T*d_ab
    else:
        raise ValueError


def count_clusters_at_dendrogram_cut(merge_distances: np.ndarray, cut_height: float) -> int:
    """Return the cluster count as an int without printing.

    Use the complete binary merge history; include heights equal to the cut."""
    # TODO Task 11
    # print(merge_distances)
    # print(cut_height)
    return len(merge_distances)+1-np.sum(np.where(merge_distances<=cut_height,1,0))


def compute_mean_silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """Return the mean Euclidean silhouette as a float without printing.

    Singleton/one-cluster scores are zero; treat -1 as an ordinary cluster."""
    # TODO Task 12
    clusters={}
    if len(np.unique(labels))==1:
        return 0.0
    for i in np.unique(labels):
        if len(X[labels==i]):
            clusters[i]=X[labels==i]
    s=0
    # print(clusters)
    for i in range(len(X)):
        point=X[i]
        point=np.asarray([point])
        cluster=labels[i]
        b=np.inf
        a=0
        for key,value in clusters.items():
            if key==cluster:
                if (len(value)>1):
                    a=np.mean(np.linalg.norm(point[:,None,:]-value[None,:,:],axis=2))*(len(value))/(len(value)-1)
                else:
                    a=0
                continue
            # print(point[:,None,:]-value[None,:,:])
            # print(np.linalg.norm(point[:,None,:]-value[None,:,:],axis=2))
            # print("done")
            b=min(np.mean(np.linalg.norm(point[:,None,:]-value[None,:,:],axis=2)),b)
        if(a==0):
            s+=0
        else:
            s+=(b-a)/max(b,a)
    return s/len(X)




def compute_cluster_purity(contingency: np.ndarray) -> float:
    """Return cluster purity as a float without printing.

    Rows=predicted clusters, columns=true classes; a zero total gives zero."""
    # TODO Task 13
    N=np.sum(contingency)
    if N==0:
        return 0.0
    purity_rows=np.max(contingency,axis=1)
    purity=np.sum(purity_rows)
    # print(contingency)
    # print(purity_rows)
    # print(purity)
    return purity/N


def compute_normalized_mutual_information(contingency: np.ndarray) -> float:
    """Return geometric NMI as a float without printing.

    Empty total: 0; both entropies zero: 1; just one zero: 0."""
    # TODO Task 14
    N=np.sum(contingency)
    if N==0:
        return 0.0
    p=contingency/N
    # p_rows is number of elements in a cluster, p_cols is no of elements in a class
    p_rows=np.sum(p,axis=1)
    p_cols=np.sum(p,axis=0)
    I=0
    for i in range(len(p_rows)):
        for j in range(len(p_cols)):
            if p[i][j]>0:
                I+=p[i][j]*np.log(p[i][j]/(p_rows[i]*p_cols[j]))
    # try to do the above in one line
    h_rows=np.sum(-1*p_rows*np.log(np.where(p_rows==0,1,p_rows)))
    h_cols=np.sum(-1*p_cols*np.log(np.where(p_cols==0,1,p_cols)))
    if h_rows==0 and h_cols==0:
        return 1.0
    elif h_rows==0 or h_cols==0:
        return 0.0
    else:
        return I/np.sqrt(h_rows*h_cols)


def compute_rand_index(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Return the Rand index as a float without printing.

    Count unordered pair agreements; return 1.0 for fewer than two rows."""
    # TODO Task 15
    num=0
    for i in range(len(labels_pred)):
        for j in range(i+1,len(labels_pred)):
            if (labels_pred[i]==labels_pred[j] and labels_true[i]==labels_true[j]) or (labels_pred[i]!=labels_pred[j] and labels_true[i]!=labels_true[j]) :
                num+=1
    if len(labels_pred)<2:
        return 1.0
    return 2*num/(len(labels_pred)*(len(labels_pred)-1))



def classify_dbscan_points(X: np.ndarray, eps: float, min_pts: int) -> np.ndarray:
    """Return an integer array of shape (N,) without printing.

    Use 2=core, 1=border, 0=noise; include self-neighbours and eps boundaries."""
    # TODO Task 16
    
    diff=np.linalg.norm(X[:,None,:]-X[None,:,:],axis=2)
    within_eps=np.where(diff<=eps,1,0)
    nbhd=np.sum(within_eps,axis=1)
    core_points_mask=np.where(nbhd>=min_pts,True,False)
    brdr_pts=np.any(diff[:,core_points_mask]<=eps,axis=1)
    labels=np.zeros(len(X))
    labels[brdr_pts]=1
    labels[core_points_mask]=2
    # print(X)
    # print(diff)
    # print(within_eps)
    # print(nbhd)
    # print(core_points_mask)
    # print(brdr_pts)
    return np.asarray(labels,dtype=int)



def compute_pca_projection(X: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Return PCA coordinates of shape (N, n_components) without printing.

    Require 1<=n_components<=min(N,D); constant data project to zero."""
    # TODO Task 17
    Xc=X-np.mean(X,axis=0)
    # print(X)
    # print(Xc)
    u,s,vh=np.linalg.svd(Xc)
    # print(vh)
    v=vh.T
    try:
        vk=v[:,np.arange(n_components)]
    except:
        raise ValueError
    return Xc@vk
    # print(vk)


def compute_birch_cf_statistics(X: np.ndarray) -> tuple:
    """Return (N, LS, SS, centroid, radius) without printing.

    N is an int, LS/centroid are (D,) arrays, SS/radius are floats.
    A centered RMS radius is permitted."""
    # TODO Task 18
    N=len(X)
    LS=np.sum(X,axis=0)
    SS=np.sum(np.linalg.norm(X,axis=1)**2)
    centroid=LS/N
    mu=np.linalg.norm(centroid)
    radius=np.sqrt(np.linalg.norm(X-centroid)**2/N)
    return (N,LS,SS,centroid,radius)
    


# -----------------------------------------------------------------------------
# Part II: complete algorithms
# -----------------------------------------------------------------------------
def assignments_to_labels(assignments):
    labels=[]
    for i in range(len(assignments)):
        row=assignments[i]
        labels.append(np.argmax(row))
    return np.array(labels,dtype=int)

def custom_kmeans_clustering(X: np.ndarray, K: int, max_iters: int = 100,
                             seed: int = 42, init: str = 'kmeans++') -> tuple:
    # TODO Task 19
    # first find the cluster centres
    if init=='kmeans++':
        C=initialize_kmeans_plus_plus(X,K,seed)
    elif init=='random':
        rng=np.random.default_rng(seed)
        indices=rng.choice(np.arange(len(X)),size=K,replace=False)
        C=X[indices]
    else:
        raise ValueError
    labels=assignments_to_labels(build_assignment_indicator_matrix(X,C))
    distortion_history=[]
    prev=-1
    # print(labels)
    for i in range(max_iters):
        c=compute_kmeans_distortion(X,C,labels)
        if prev==c:
            break
        else:
            prev=c
        distortion_history.append(c)
        C=update_cluster_centroids(X,labels,K)
        c=compute_kmeans_distortion(X,C,labels)
        if prev==c:
            break
        else:
            prev=c
        distortion_history.append(c)
        labels=assignments_to_labels(build_assignment_indicator_matrix(X,C))
    return labels,C,distortion_history


def custom_minibatch_kmeans(X: np.ndarray, K: int, batch_size: int,
                            max_iters: int = 200, seed: int = 42) -> tuple:
    # TODO Task 20
    rng=np.random.default_rng(seed)
    
    centroid_idx=rng.choice(np.arange(len(X)),size=K,replace=False)
    C=X[centroid_idx]
    distortion_history=[]
    labels=None
    counts=[0]*K
    prev=-1
    for i in range(max_iters):
        batch_indices=rng.choice(np.arange(len(X)),size=min(len(X),batch_size),replace=False)
        C,counts=mini_batch_centroid_update(X,C,batch_indices,counts)
        labels=assignments_to_labels(build_assignment_indicator_matrix(X,C))
        c=compute_kmeans_distortion(X,C,labels)
        if prev==c:
            break
        else:
            prev=c
        distortion_history.append(c)
        
        
        # print(labels)
        # print(C)
        # print(prev)
        # print(counts)
    return labels,C,distortion_history,counts


def custom_agglomerative_clustering(X: np.ndarray, K: int, linkage: str = 'average') -> tuple:
    # TODO Task 21
    distances=np.linalg.norm(X[:,None,:]-X[None,:,:],axis=2)
    # now i have a,b and i need to merge them and keep it as a new cluster
    N=len(X)
    sizes=[1]*N
    distances[np.arange(N),np.arange(N)]=np.inf
    merge_history=[]
    labels=np.arange(len(X))
    for _ in range(N-K):
        flat_idx = np.argmin(distances)
        c1, c2 = flat_idx%len(distances), flat_idx/len(distances)
        min_dist=np.min(distances)
        sizes.append(sizes[c1]+sizes[c2])
        merge_history.append((int(c1),int(c2),float(min_dist),int(sizes[N+_])))
        # now i need to add the new clusters shit
        # first ill make them all infinity
        distances=distances.tolist()
        new_row=[]
        for i in range(len(distances)):
            d_ac=distances[c1][i]
            d_bc=distances[c2][i]
            d_ab=min_dist
            n_a=sizes[c1]
            n_b=sizes[c2]
            n_c=sizes[i]
            x=lance_williams_update(d_ac,d_bc,d_ab,n_a,n_b,n_c,linkage)
            distances[i].append(x)
            new_row.append(x)
        new_row.append(np.inf)
        distances.append(new_row)
        distances=np.array(distances)
        distances[c1]=np.inf
        distances[:,c1]=np.inf
        distances[c2]=np.inf
        distances[:,c2]=np.inf
        for i in range(len(labels)):
            if labels[i]==c1 or labels[i]==c2:
                labels[i]=N+_
    count,labels=np.unique(labels,return_inverse=True)
    return labels,merge_history



def custom_dbscan(X: np.ndarray, eps: float, min_pts: int) -> np.ndarray:
    # TODO Task 22
    labels=classify_dbscan_points(X,eps,min_pts)
    new_labels=[0]*len(X)
    visited=np.zeros(len(X),dtype=bool)
    count=0
    for i in range(len(X)):
        if labels[i]==0:
            new_labels[i]=-1
        if labels[i]==0 or labels[i]==1 or visited[i]==True:
            continue
        q=deque()
        q.append(i)
        visited[i]=True
        new_labels[i]=count
        while q:
            curr=q.popleft()
            if labels[curr]==1:
                continue
            # find elements in neighbourhood of curr
            point=X[curr]
            neighbours=np.argwhere(np.linalg.norm(X-point,axis=1)<=eps)
            # print(neighbours)
            for n in neighbours:
                a=n[0]
                if visited[a]: continue
                q.append(a)
                visited[a]=True
                new_labels[a]=count
        count+=1
    return np.array(new_labels)

def custom_birch_clustering(X: np.ndarray, K: int, threshold: float, seed: int = 42) -> tuple:
    # TODO Task 23
    compute_birch_cf_statistics 
    cf=[]
    # store the ones in the X and the cluster feature
    for point in X:
        if cf == []:
            cf.append([1,point,np.linalg.norm(point)**2])
            continue
        min_dist=np.inf
        min_idx=0
        for _ in range(len(cf)):
            c=cf[_]
            centroid=c[1]/c[0]
            if min_dist>np.linalg.norm(point-centroid):
                min_dist=np.linalg.norm(point-centroid)
                min_idx=_
        old=cf[min_idx]
        new=[old[0]+1,old[1]+point,old[2]+np.linalg.norm(point)**2]
        mu=np.linalg.norm(new[1]/new[0])
        if np.sqrt(new[2]/new[0] - (mu)**2)<=threshold:
            cf[min_idx]=new
        else:
            cf.append([1,point,np.linalg.norm(point)**2])
    cf_counts,cf_LS,cf_SS=[],[],[]
    for i in range(len(cf)):
        cf_counts.append(cf[i][0])
        cf_LS.append(cf[i][1])
        cf_SS.append(cf[i][2])
    cf_counts=np.array(cf_counts)
    cf_LS=np.array(cf_LS)
    cf_SS=np.array(cf_SS)
    cf_centroids=cf_LS/cf_counts[:,None]
    cf_mu=np.linalg.norm(cf_centroids,axis=1)
    cf_radii=np.sqrt(cf_SS/cf_counts - cf_mu**2)
    cf_labels,C,dist_history=custom_kmeans_clustering(cf_centroids,K)
    labels=cf_labels[np.argmin(np.linalg.norm(X[:,None,:]-cf_centroids[None,:,:],axis=2),axis=1)]
    return labels,cf_counts,cf_centroids,cf_radii   

def _contingency(y, z):
    uy = np.unique(y); uz = np.unique(z)
    return np.array([[np.sum((y == a) & (z == b)) for b in uz] for a in uy])




def run_clustering_laboratory(X: np.ndarray, labels_true: np.ndarray, K: int,
                              dbscan_eps: float, dbscan_min_pts: int,
                              birch_threshold: float = 0.75, seed: int = 42) -> dict:
    labels_true=np.asarray(labels_true); results={}
    def metrics(labels):
        return {'silhouette':compute_mean_silhouette_score(X,labels),'nmi':compute_normalized_mutual_information(_contingency(labels_true,labels)),'rand_index':compute_rand_index(labels_true,labels)}
    lk,C,h=custom_kmeans_clustering(X,K,seed=seed); results['kmeans']={'labels':lk,**metrics(lk),'distortion':float(h[-1]),'centroids':C}
    lm,Cm,hm,counts=custom_minibatch_kmeans(X,K,batch_size=min(40,len(X)),seed=seed+1); results['minibatch_kmeans']={'labels':lm,**metrics(lm),'distortion':float(hm[-1]),'centroids':Cm,'counts':counts}
    la,H=custom_agglomerative_clustering(X,K,linkage='average'); results['agglomerative_average']={'labels':la,**metrics(la),'merge_history':H}
    ld=custom_dbscan(X,dbscan_eps,dbscan_min_pts); results['dbscan']={'labels':ld,**metrics(ld),'noise_count':int((ld==-1).sum())}
    lb,cc,ccen,cr=custom_birch_clustering(X,K,birch_threshold,seed=seed+2); results['birch']={'labels':lb,**metrics(lb),'cf_counts':cc,'cf_centroids':ccen,'cf_radii':cr,'leaf_cf_count':int(len(cc))}
    return results