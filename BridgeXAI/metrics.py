import numpy as np
from sklearn import metrics as skmetrics
import warnings
warnings.filterwarnings("ignore")

class Metrictor:
    def __init__(self):
        self._reporter_ = {
            "ACC": self.ACC, 
            "AUC": self.AUC, 
            "Precision": self.Precision, 
            "Recall": self.Recall, 
            "F1": self.F1, 
            "LOSS": self.LOSS, 
            # "Hit@k": self.HitAtK,
            # "pP@k": self.pPAtK
        }
        self.protein_indices = None  # Will be set when needed
    def __call__(self, report, end='\n'):
        res = {}
        for mtc in report:
            v = self._reporter_[mtc]()
            
            print(f" {mtc}={v:6.3f}", end=';')
            res[mtc] = v
        print(end=end)
        return res

    def set_data(self, Y_prob_pre, Y, protein_indices=None, threshold=0.5):
        self.Y = Y.astype('int')
        if len(Y_prob_pre.shape)>1:
            self.Y_prob_pre = Y_prob_pre[:,1]
            self.Y_pre = Y_prob_pre.argmax(axis=-1)
        else:
            self.Y_prob_pre = Y_prob_pre
            self.Y_pre = (Y_prob_pre>threshold).astype('int')
        self.protein_indices = protein_indices

    @staticmethod
    def table_show(resList, report, rowName='CV'):
        lineLen = len(report)*8 + 6
        print("="*(lineLen//2-6) + "FINAL RESULT" + "="*(lineLen//2-6))
        print(f"{'-':^6}" + "".join([f"{i:>8}" for i in report]))
        for i,res in enumerate(resList):
            print(f"{rowName+'_'+str(i+1):^6}" + "".join([f"{res[j]:>8.3f}" for j in report]))
        print(f"{'MEAN':^6}" + "".join([f"{np.mean([res[i] for res in resList]):>8.3f}" for i in report]))
        print("======" + "========"*len(report))
    def each_class_indictor_show(self, id2lab):
        print('Waiting for finishing...')

    def ACC(self):
        return ACC(self.Y_pre, self.Y)
    def AUC(self):
        return AUC(self.Y_prob_pre,self.Y)
    def Precision(self):
        return Precision(self.Y_pre, self.Y)
    def Recall(self):
        return Recall(self.Y_pre, self.Y)
    def F1(self):
        return F1(self.Y_pre, self.Y)
    def LOSS(self):
        return LOSS(self.Y_prob_pre,self.Y)
    # def HitAtK(self):
    #     return HitK(self.Y_prob_pre, self.Y, k=7980)
    # def pPAtK(self):
    #     return pPAtK(self.Y_prob_pre, self.Y, self.protein_indices, k=10)

def ACC(Y_pre, Y):
    return (Y_pre==Y).sum() / len(Y)

def AUC(Y_prob_pre, Y):
    return skmetrics.roc_auc_score(Y, Y_prob_pre)

def Precision(Y_pre, Y):
    return skmetrics.precision_score(Y, Y_pre)

def Recall(Y_pre, Y):
    return skmetrics.recall_score(Y, Y_pre)

def F1(Y_pre, Y):
    return skmetrics.f1_score(Y, Y_pre)

def LOSS(Y_prob_pre, Y):
    Y_prob_pre,Y = Y_prob_pre.reshape(-1),Y.reshape(-1)
    Y_prob_pre[Y_prob_pre>0.99] -= 1e-3
    Y_prob_pre[Y_prob_pre<0.01] += 1e-3
    return -np.mean(Y*np.log(Y_prob_pre) + (1-Y)*np.log(1-Y_prob_pre))

# def HitK(Y_prob_pre, Y, k=50, log=False):
#     """
#     Calculate Hit@k metric for link prediction.
#     For each positive sample, check if its prediction score is higher than the kth highest negative sample.
    
#     Args:
#         Y_prob_pre: Predicted probabilities
#         Y: True labels (1 for positive interactions, 0 for negative)
#         k: Number of negative samples to consider
#         log: Boolean flag to control logging output
    
#     Returns:
#         Hit@k score: Ratio of positive samples that rank higher than the kth negative sample
#     """
#     if log:
#         print(f"\nCalculating Hit@{k}:")
#         print(f"Total predictions: {len(Y_prob_pre)}")
#         print(f"Total positive interactions: {np.sum(Y)}")
#         print(f"Total negative interactions: {np.sum(Y == 0)}")
    
#     # Get prediction scores for negative samples
#     neg_scores = Y_prob_pre[Y == 0]
#     if len(neg_scores) < k:
#         if log:
#             print(f"Warning: Only {len(neg_scores)} negative samples available, using all of them")
#         k = len(neg_scores)
    
#     # Sort negative scores in descending order and get the kth score
#     neg_scores_sorted = np.sort(neg_scores)[::-1]
#     kth_neg_score = neg_scores_sorted[k-1]
    
#     if log:
#         print(f"\nKth negative score: {kth_neg_score:.4f}")
    
#     # Get prediction scores for positive samples
#     pos_scores = Y_prob_pre[Y == 1]
    
#     # Count how many positive samples have scores higher than kth negative
#     hits = np.sum(pos_scores > kth_neg_score)
    
#     if log:
#         print(f"\nNumber of positive samples above kth negative: {hits}")
#         print(f"Total positive samples: {len(pos_scores)}")
    
#     # Calculate the ratio
#     hit_k_score = hits / len(pos_scores) if len(pos_scores) > 0 else 0
    
#     if log:
#         print(f"Hit@{k} score: {hit_k_score:.4f}")
    
#     return hit_k_score

# def pPAtK(Y_prob_pre, Y, protein_indices, k=10):
#     """
#     Calculate protein-level precision at k (pP@k).
    
#     Formula: pP@k = (1/m) * Σ(Σ(y(i,j))/k)
#     where:
#     - m is the number of proteins
#     - ^sk_r(i) is the set of k most possible drugs recalled by the model for protein i
#     - y(i,j) is the true interaction value (0 or 1) for the pair of protein i and drug j
    
#     Args:
#         Y_prob_pre: Predicted probabilities for each protein-drug pair
#         Y: True labels (1 for positive interactions, 0 for negative)
#         protein_indices: Array indicating which protein each prediction corresponds to
#         k: Number of top predictions to consider for each protein
    
#     Returns:
#         pP@k score: Average precision at k across all proteins
#     """
#     if protein_indices is None:
#         raise ValueError("protein_indices must be provided to calculate pP@k")
    
#     # Get unique proteins (m in the formula)
#     unique_proteins = np.unique(protein_indices)

#     m = len(unique_proteins)  # number of proteins
#     total_precision = 0
    
#     # For each protein i
#     for protein in unique_proteins:
#         # Get all predictions and labels for this protein
#         protein_mask = (protein_indices == protein)
#         protein_scores = Y_prob_pre[protein_mask]  # Prediction scores for all drugs with this protein
#         protein_labels = Y[protein_mask]          # True labels for all drugs with this protein
        
#         # Get the set of k most possible drugs (^sk_r(i) in the formula)
#         if len(protein_scores) < k:
#             k_actual = len(protein_scores)
#         else:
#             k_actual = k
            
#         # Get indices of top k predictions
#         top_k_indices = np.argsort(protein_scores)[-k_actual:]  # Indices of top k drugs
        
#         # Calculate precision for this protein
#         # Sum of true interactions (y(i,j)) in top k predictions divided by k
#         true_positives = np.sum(protein_labels[top_k_indices])  # Σ(y(i,j)) for drugs in ^sk_r(i)
#         precision = true_positives / k_actual
        
#         total_precision += precision
    
#     # Calculate average precision across all proteins
#     # (1/m) * Σ(...) in the formula
#     p_p_at_k = total_precision / m if m > 0 else 0
    
#     return p_p_at_k

    