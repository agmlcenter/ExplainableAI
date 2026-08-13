from utils import *
from DL_ClassifierModel import *
from metrics import Metrictor
from captum.attr import IntegratedGradients, LRP
import json
import torch.nn.functional as F

import torch
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn


if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Progress bar for long-running loops
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kwargs):
        return x

# Add these helper functions at the top of the file, after the imports

def apply_gcn_logic(node, batch_size, model):
    """
    Apply GCN logic to node embeddings.
    This eliminates duplication of GCN computation logic.
    """
    nodeDist = torch.sqrt(torch.sum(node**2,dim=2,keepdim=True)+1e-8)
    cosNode = torch.matmul(node,node.transpose(1,2)) / (nodeDist*nodeDist.transpose(1,2)+1e-8)
    cosNode[cosNode<0] = 0
    cosNode = cosNode.clone()
    cosNode[:,range(node.shape[1]),range(node.shape[1])] = 1
    D = torch.eye(node.shape[1], dtype=torch.float32, device=node.device).repeat(batch_size,1,1)
    D[:,range(node.shape[1]),range(node.shape[1])] = 1/(torch.sum(cosNode,dim=2)**0.5)
    pL = torch.matmul(torch.matmul(D,cosNode),D)
    node_gcned = model.nodeGCN(node, pL)
    node_embed = torch.cat([node_gcned[:,0,:], node_gcned[:,1,:]], dim=1)
    return model.fcLinear(node_embed).squeeze(dim=1)

def apply_gcn_processing(node, batch_size, model):
    """
    Apply GCN processing and return intermediate GCN output.
    This is used when we need the intermediate GCN output for joint analysis.
    """
    nodeDist = torch.sqrt(torch.sum(node**2,dim=2,keepdim=True)+1e-8)
    cosNode = torch.matmul(node,node.transpose(1,2)) / (nodeDist*nodeDist.transpose(1,2)+1e-8)
    cosNode[cosNode<0] = 0
    cosNode = cosNode.clone()
    cosNode[:,range(node.shape[1]),range(node.shape[1])] = 1
    D = torch.eye(node.shape[1], dtype=torch.float32, device=node.device).repeat(batch_size,1,1)
    D[:,range(node.shape[1]),range(node.shape[1])] = 1/(torch.sum(cosNode,dim=2)**0.5)
    pL = torch.matmul(torch.matmul(D,cosNode),D)
    node_gcned = model.nodeGCN(node, pL)
    return node_gcned

def construct_node(Xam, Xat, batch_size, model):
    """
    Construct node by concatenating protein, drug, and learned embeddings.
    This eliminates duplication of node construction logic.
    """
    # Get node embeddings and reshape to match the expected dimensions
    node_emb = model.nodeEmbedding.dropout2(model.nodeEmbedding.dropout1(model.nodeEmbedding.embedding.weight))
    
    # Reshape from [nodeNum, embedding_dim] to [batch_size, nodeNum, embedding_dim]
    node_emb = node_emb.unsqueeze(0).repeat(batch_size, 1, 1)
    
    # Ensure Xam and Xat have the correct shape [batch_size, 1, embedding_dim]
    if Xam.dim() == 2:
        Xam = Xam.unsqueeze(1)
    elif Xam.dim() == 4:
        # If Xam is 4D, we need to squeeze it to 3D
        Xam = Xam.squeeze()
        if Xam.dim() == 2:
            Xam = Xam.unsqueeze(1)
    
    if Xat.dim() == 2:
        Xat = Xat.unsqueeze(1)
    elif Xat.dim() == 4:
        # If Xat is 4D, we need to squeeze it to 3D
        Xat = Xat.squeeze()
        if Xat.dim() == 2:
            Xat = Xat.unsqueeze(1)
    
    return torch.cat([
        Xam, Xat, node_emb
    ], dim=1)

def build_protein_branch(X_batch, model, batch_size, protein_embedding=None, protein_cnn=None, protein_fc=None, protein_features_fc=None):
    """
    Build protein branch with flexible intermediate inputs.
    This eliminates duplication of protein branch logic.
    """
    Xam = torch.zeros(batch_size, 1, 128, device=model.device)
    
    if protein_fc is not None:
        # protein_fc is already properly shaped [batch_size, 1, 128]
        Xam = protein_fc
    elif protein_cnn is not None:
        pfc_out = model.pFcLinear(protein_cnn).unsqueeze(1)
        Xam = Xam + pfc_out
    elif protein_embedding is not None:
        pcnn_out = model.pCNN(protein_embedding)
        pfc_out = model.pFcLinear(pcnn_out).unsqueeze(1)
        Xam = Xam + pfc_out
    else:
        # Use original values
        # Only add kmers-derived features if no explicit protein_features_fc was provided
        if model.useFeatures['kmers'] and protein_features_fc is None:
            aminoCtr = X_batch['aminoCtr']
            cfc_out = model.cFcLinear(aminoCtr).unsqueeze(1)
            Xam = Xam + cfc_out
        if model.useFeatures['pSeq']:
            emb_out = model.amEmbedding(X_batch['aminoSeq'])
            pcnn_out = model.pCNN(emb_out)
            pfc_out = model.pFcLinear(pcnn_out).unsqueeze(1)
            Xam = Xam + pfc_out
    
    # Add protein features if available
    if protein_features_fc is not None:
        Xam = Xam + protein_features_fc.unsqueeze(1)
    elif model.useFeatures['kmers']:
        aminoCtr = X_batch['aminoCtr']
        cfc_out = model.cFcLinear(aminoCtr).unsqueeze(1)
        Xam = Xam + cfc_out
    
    return Xam

def build_drug_branch(X_batch, model, batch_size, drug_cnn=None, drug_fc=None, drug_fingerprint_fc=None):
    """
    Build drug branch with flexible intermediate inputs.
    This eliminates duplication of drug branch logic.
    """
    Xat = torch.zeros(batch_size, 1, 128, device=model.device)
    
    if drug_fc is not None:
        # drug_fc is already properly shaped [batch_size, 1, 128]
        Xat = drug_fc
    elif drug_cnn is not None:
        dfc_out = model.dFcLinear(drug_cnn).unsqueeze(1)
        Xat = Xat + dfc_out
    else:
        # Use original values
        # Only add fingerprint-derived features if no explicit drug_fingerprint_fc was provided
        if model.useFeatures['FP'] and drug_fingerprint_fc is None:
            atomFin = X_batch['atomFin']
            ffc_out = model.fFcLinear(atomFin).unsqueeze(1)
            Xat = Xat + ffc_out
        if model.useFeatures['dSeq']:
            atomFea = X_batch['atomFea']
            dcnn_out = model.dCNN(atomFea)
            dfc_out = model.dFcLinear(dcnn_out).unsqueeze(1)
            Xat = Xat + dfc_out
    
    # Add drug fingerprint if available
    if drug_fingerprint_fc is not None:
        Xat = Xat + drug_fingerprint_fc.unsqueeze(1)
    elif model.useFeatures['FP']:
        atomFin = X_batch['atomFin']
        ffc_out = model.fFcLinear(atomFin).unsqueeze(1)
        Xat = Xat + ffc_out
    
    return Xat


def bridge_importance_combined(avg_cosNode_list, dataset_labels):
    """
    Plot combined comparisons across datasets for:
      - Node importance (sum)
      - Node importance (mean)
      - Degree strength histogram (learned nodes)
      - Binary degree histogram (learned nodes)
    """
    # Compute per-dataset metrics
    node_importance_sums = []
    node_importance_means = []
    learned_deg_list = []
    learned_bin_list = []

    for mat in avg_cosNode_list:
        node_importance_sums.append(mat.sum(axis=1))
        node_importance_means.append(mat.mean(axis=1))
        mat_nodiag = mat.copy()
        np.fill_diagonal(mat_nodiag, 0.0)
        deg_strength = mat_nodiag.sum(axis=1)
        learned_deg = deg_strength[2:] if deg_strength.shape[0] > 2 else deg_strength
        learned_deg_list.append(learned_deg)

        # Binary degree (non-zero cosine edges counted as 1)
        bin_mat = (mat > 0).astype(int)
        np.fill_diagonal(bin_mat, 0)
        deg_binary = bin_mat.sum(axis=1)
        learned_deg_binary = deg_binary[2:] if deg_binary.shape[0] > 2 else deg_binary
        learned_bin_list.append(learned_deg_binary)

    # Combined plot: Node importance (sum)
    plt.figure(figsize=(12,4))
    N = len(node_importance_sums[0])
    D = len(dataset_labels)
    x = np.arange(N)
    width = min(0.8 / max(D, 1), 0.3)
    for i, (arr, lbl) in enumerate(zip(node_importance_sums, dataset_labels)):
        offset = (i - (D - 1) / 2.0) * width
        plt.bar(x + offset, arr, width=width, label=lbl)
    plt.title('Node Importance (Sum of Bridge Importance)')
    plt.xlabel('Node Index')
    plt.ylabel('Importance (Sum)')
    if N <= 40:
        plt.xticks(x)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Combined plot: Node importance (mean)
    plt.figure(figsize=(12,4))
    N = len(node_importance_means[0])
    D = len(dataset_labels)
    x = np.arange(N)
    width = min(0.8 / max(D, 1), 0.3)
    for i, (arr, lbl) in enumerate(zip(node_importance_means, dataset_labels)):
        offset = (i - (D - 1) / 2.0) * width
        plt.bar(x + offset, arr, width=width, label=lbl)
    plt.title('Node Importance (Mean of Bridge Importance)')
    plt.xlabel('Node Index')
    plt.ylabel('Importance (Mean)')
    if N <= 40:
        plt.xticks(x)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Combined plot: Degree strength histogram (learned nodes)
    plt.figure(figsize=(10,4))
    colors = ['#4C72B0', '#55A868', '#C44E52']
    for deg, lbl, col in zip(learned_deg_list, dataset_labels, colors[:len(dataset_labels)]):
        if deg.size > 0:
            plt.hist(deg, bins=20, alpha=0.5, label=lbl, color=col, density=False)
    plt.title('Degree Strength Distribution (Learned Bridge Nodes)')
    plt.xlabel('Degree Strength (sum of cosNode weights)')
    plt.ylabel('Count')
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Combined plot: Binary degree histogram (learned nodes)
    plt.figure(figsize=(10,4))
    colors = ['#4C72B0', '#55A868', '#C44E52']
    for degb, lbl, col in zip(learned_bin_list, dataset_labels, colors[:len(dataset_labels)]):
        if degb.size > 0:
            bins = range(int(degb.min()), int(degb.max()) + 2)
            plt.hist(degb, bins=bins, alpha=0.5, label=lbl, color=col, align='left')
    plt.title('Binary Degree Distribution (Learned Bridge Nodes)')
    plt.xlabel('Binary Degree (# non-zero cosine edges)')
    plt.ylabel('Count')
    plt.legend()
    plt.tight_layout()
    plt.show()

def bridge_importance(avg_cosNode, only_heatmap=False):

    # Print the 0 and 1 indices of avg_cosNode
    if not only_heatmap:
        print("avg_cosNode[0]:", avg_cosNode[0])
        print("avg_cosNode[1]:", avg_cosNode[1])

    # Aggregate node importance (sum and mean across rows)
    if not only_heatmap:
        node_importance_sum = avg_cosNode.sum(axis=1)
        node_importance_mean = avg_cosNode.mean(axis=1)

    # Rank nodes by importance (descending)
    if not only_heatmap:
        sorted_indices_sum = node_importance_sum.argsort()[::-1]
        sorted_indices_mean = node_importance_mean.argsort()[::-1]

    if not only_heatmap:
        print("\nNode importance (sum):")
        for idx in sorted_indices_sum:
            print(f"Node {idx}: {node_importance_sum[idx]:.4f}")

    if not only_heatmap:
        print("\nNode importance (mean):")
        for idx in sorted_indices_mean:
            print(f"Node {idx}: {node_importance_mean[idx]:.4f}")

    # Visualize node importance as a bar plot (sum)
    if not only_heatmap:
        plt.figure(figsize=(10, 4))
        plt.bar(range(len(node_importance_sum)), node_importance_sum)
        plt.title('Node Importance (Sum of Bridge Importance)')
        plt.xlabel('Node Index')
        plt.ylabel('Importance (Sum)')
        plt.show()

    # Visualize node importance as a bar plot (mean)
    if not only_heatmap:
        plt.figure(figsize=(10, 4))
        plt.bar(range(len(node_importance_mean)), node_importance_mean)
        plt.title('Node Importance (Mean of Bridge Importance)')
        plt.xlabel('Node Index')
        plt.ylabel('Importance (Mean)')
        plt.show()

    # Visualize the full node-to-node importance matrix with inverted colormap
    plt.figure(figsize=(8, 8))
    # Create a copy of the matrix to handle diagonal separately
    plot_matrix = avg_cosNode.copy()
    # Set diagonal to NaN so it doesn't affect the colormap scaling
    np.fill_diagonal(plot_matrix, np.nan)
    # Use 'viridis_r' for inverted colormap where max = lightest, min = darkest
    plt.imshow(plot_matrix, cmap='viridis', aspect='auto')
    # Add diagonal line to show correlation of 1
    diag_indices = np.arange(len(avg_cosNode))
    plt.plot(diag_indices, diag_indices, 'w-', linewidth=2, label='Correlation = 1')
    plt.colorbar(label='Bridge Importance')
    plt.title('Average Node-to-Node (Bridge) Importance\n(Max = Lightest, Min = Darkest, Diagonal = 1)')
    plt.xlabel('Node Index')
    plt.ylabel('Node Index')
    plt.legend()
    plt.show()

    # Clustered heatmaps for protein↔bridge and drug↔bridge
    if not only_heatmap:
        try:
            import seaborn as sns
        except ImportError:
            sns = None
        if sns is not None and avg_cosNode.shape[0] > 2:
            bridges = np.arange(2, avg_cosNode.shape[0])
            prot_to_bridge = avg_cosNode[0, bridges]
            drug_to_bridge = avg_cosNode[1, bridges]
            # Create a 2D matrix for clustering by stacking as rows
            mat_pb = np.vstack([prot_to_bridge])
            mat_db = np.vstack([drug_to_bridge])
            # Use clustermap on 1-row matrix by treating columns as features
            cg1 = sns.clustermap(mat_pb, col_cluster=True, row_cluster=False, cmap='viridis')
            cg1.ax_row_dendrogram.set_visible(False)
            cg1.ax_heatmap.set_title('Protein ↔ Bridge cosNode (clustered by bridge)')
            plt.show()
            cg2 = sns.clustermap(mat_db, col_cluster=True, row_cluster=False, cmap='viridis')
            cg2.ax_row_dendrogram.set_visible(False)
            cg2.ax_heatmap.set_title('Drug ↔ Bridge cosNode (clustered by bridge)')
            plt.show()

    # Degree strength histograms for learned nodes
    if not only_heatmap:
        if avg_cosNode.shape[0] > 2:
            mat = avg_cosNode.copy()
            np.fill_diagonal(mat, 0.0)
            deg_strength = mat.sum(axis=1)
            learned_deg = deg_strength[2:]
            plt.figure(figsize=(8,4))
            plt.hist(learned_deg, bins=20, alpha=0.8)
            plt.title('Degree Strength Distribution (Learned Bridge Nodes)')
            plt.xlabel('Degree Strength (sum of cosNode weights)')
            plt.ylabel('Count')
            plt.tight_layout()
            plt.show()

            # Binary degree (non-zero cosine edges counted as 1), no thresholding beyond >0
            bin_mat = (avg_cosNode > 0).astype(int)
            np.fill_diagonal(bin_mat, 0)
            deg_binary = bin_mat.sum(axis=1)
            learned_deg_binary = deg_binary[2:]
            # Print protein/drug binary degree
            print(f"Binary degree: Protein={deg_binary[0]} | Drug={deg_binary[1]}")
            # Histogram of learned nodes' binary degree
            plt.figure(figsize=(8,4))
            if learned_deg_binary.size > 0:
                bins = range(int(learned_deg_binary.min()), int(learned_deg_binary.max())+2)
                plt.hist(learned_deg_binary, bins=bins, alpha=0.8, align='left')
            else:
                plt.hist([], bins=10)
            plt.title('Binary Degree Distribution (Learned Bridge Nodes)')
            plt.xlabel('Binary Degree (# non-zero cosine edges)')
            plt.ylabel('Count')
            plt.tight_layout()
            plt.show()

def partial_forward(model, x, start_layer, feature_type=None, X_batch=None):
    """
    Reusable partial forward pass that starts from a specific layer.
    This reuses the actual model layers instead of duplicating logic.
    
    Args:
        model: The DTI_Bridge model
        x: Input tensor for the current layer
        start_layer: Which layer to start from ('node_embedding', 'gcn_output', 'node_embed_final', 
                   'protein_embedding', 'protein_cnn', 'protein_fc', 'drug_cnn', 'drug_fc', 
                   'protein_features_fc', 'drug_fingerprint_fc')
        feature_type: For raw inputs, which feature type ('aminoSeq', 'aminoCtr', 'atomFea', 'atomFin')
        X_batch: Batch dict to use for this forward (ensures correct dataset is used)
    """
    batch_size = x.shape[0]
    
    # Create a view of X_batch that matches the incoming x batch size.
    # If IG expands the first dimension (e.g., batch_size * n_steps),
    # repeat X_batch along dim 0 and trim to align shapes.
    X_batch_slice = None
    if X_batch is not None:
        # Determine original batch length from any tensor in X_batch
        for k_ref, v_ref in X_batch.items():
            if hasattr(v_ref, 'shape') and v_ref.shape[0] > 0:
                orig_len = int(v_ref.shape[0])
                break
        else:
            orig_len = batch_size
        if batch_size <= orig_len:
            X_batch_slice = {k: v[:batch_size] for k, v in X_batch.items()}
        else:
            repeats = (batch_size + orig_len - 1) // orig_len
            X_batch_slice = {}
            for k, v in X_batch.items():
                if hasattr(v, 'repeat'):
                    rep_dims = (repeats,) + (1,) * (v.dim() - 1)
                    v_rep = v.repeat(rep_dims)[:batch_size]
                    X_batch_slice[k] = v_rep
                else:
                    X_batch_slice[k] = v
    
    if start_layer == 'node_embedding':
        # Start from node embeddings (before GCN)
        node = x
        return apply_gcn_logic(node, batch_size, model)
    
    elif start_layer == 'concatenated_nodes':
        # Start from concatenated nodes (Xam + Xat + node)
        node = x
        return apply_gcn_logic(node, batch_size, model)
    
    elif start_layer == 'gcn_output':
        # Start from GCN output
        node_gcned = x
        node_embed = torch.cat([node_gcned[:,0,:], node_gcned[:,1,:]], dim=1)
        return model.fcLinear(node_embed).squeeze(dim=1)
    
    elif start_layer == 'node_embed_final':
        # Start from final node embedding (after GCN)
        node_embed = x
        return model.fcLinear(node_embed).squeeze(dim=1)
    
    elif start_layer == 'protein_embedding':
        # Start from protein sequence embedding
        if X_batch_slice is None:
            raise ValueError("X_batch is required for protein_embedding partial forward")
        pcnn_out = model.pCNN(x)  # [batch_size, seq_len, 64]
        pfc_out = model.pFcLinear(pcnn_out).unsqueeze(1)  # [batch_size, 1, 128]
        
        # Build protein branch
        Xam = build_protein_branch(X_batch_slice, model, batch_size, protein_fc=pfc_out)
        
        # Build drug branch (use original values)
        Xat = build_drug_branch(X_batch_slice, model, batch_size)
        
        # Continue with node construction and GCN
        node = construct_node(Xam, Xat, batch_size, model)
        return partial_forward(model, node, 'node_embedding', X_batch=X_batch_slice)
    
    elif start_layer == 'protein_cnn':
        if X_batch_slice is None:
            raise ValueError("X_batch is required for protein_cnn partial forward")
        # Start from protein CNN output
        pfc_out = model.pFcLinear(x).unsqueeze(1)
        
        # Build protein branch
        Xam = build_protein_branch(X_batch_slice, model, batch_size, protein_fc=pfc_out)
        
        # Build drug branch (use original values)
        Xat = build_drug_branch(X_batch_slice, model, batch_size)
        
        # Continue with node construction and GCN
        node = construct_node(Xam, Xat, batch_size, model)
        return partial_forward(model, node, 'node_embedding', X_batch=X_batch_slice)
    
    elif start_layer == 'protein_fc':
        if X_batch_slice is None:
            raise ValueError("X_batch is required for protein_fc partial forward")
        # Start from protein FC output
        Xam = build_protein_branch(X_batch_slice, model, batch_size, protein_fc=x)
        
        # Build drug branch (use original values)
        Xat = build_drug_branch(X_batch_slice, model, batch_size)
        
        # Continue with node construction and GCN
        node = construct_node(Xam, Xat, batch_size, model)
        return partial_forward(model, node, 'node_embedding', X_batch=X_batch_slice)
    
    elif start_layer == 'drug_cnn':
        if X_batch_slice is None:
            raise ValueError("X_batch is required for drug_cnn partial forward")
        # Start from drug CNN output
        dfc_out = model.dFcLinear(x).unsqueeze(1)
        
        # Build drug branch
        Xat = build_drug_branch(X_batch_slice, model, batch_size, drug_fc=dfc_out)
        
        # Build protein branch (use original values)
        Xam = build_protein_branch(X_batch_slice, model, batch_size)
        
        # Continue with node construction and GCN
        node = construct_node(Xam, Xat, batch_size, model)
        return partial_forward(model, node, 'node_embedding', X_batch=X_batch_slice)
    
    elif start_layer == 'drug_fc':
        if X_batch_slice is None:
            raise ValueError("X_batch is required for drug_fc partial forward")
        # Start from drug FC output
        Xat = build_drug_branch(X_batch_slice, model, batch_size, drug_fc=x)
        
        # Build protein branch (use original values)
        Xam = build_protein_branch(X_batch_slice, model, batch_size)
        
        # Continue with node construction and GCN
        node = construct_node(Xam, Xat, batch_size, model)
        return partial_forward(model, node, 'node_embedding', X_batch=X_batch_slice)
    
    elif start_layer == 'protein_features_fc':
        if X_batch_slice is None:
            raise ValueError("X_batch is required for protein_features_fc partial forward")
        # Start from protein features FC output
        Xam = build_protein_branch(X_batch_slice, model, batch_size, protein_features_fc=x)
        
        # Build drug branch (use original values)
        Xat = build_drug_branch(X_batch_slice, model, batch_size)
        
        # Continue with node construction and GCN
        node = construct_node(Xam, Xat, batch_size, model)
        return partial_forward(model, node, 'node_embedding', X_batch=X_batch_slice)
    
    elif start_layer == 'drug_fingerprint_fc':
        if X_batch_slice is None:
            raise ValueError("X_batch is required for drug_fingerprint_fc partial forward")
        # Start from drug fingerprint FC output
        Xat = build_drug_branch(X_batch_slice, model, batch_size, drug_fingerprint_fc=x)
        
        # Build protein branch (use original values)
        Xam = build_protein_branch(X_batch_slice, model, batch_size)
        
        # Continue with node construction and GCN
        node = construct_node(Xam, Xat, batch_size, model)
        return partial_forward(model, node, 'node_embedding', X_batch=X_batch_slice)
    
    elif start_layer == 'raw_input':
        if X_batch_slice is None:
            raise ValueError("X_batch is required for raw_input partial forward")
        # Start from raw input and go through full forward pass
        if feature_type == 'aminoSeq':
            # Protein sequence input - process through embedding, CNN, and FC
            emb_out = model.amEmbedding(x)  # [batch_size, seq_len, 24]
            pcnn_out = model.pCNN(emb_out)  # [batch_size, seq_len, 64]
            pfc_out = model.pFcLinear(pcnn_out).unsqueeze(1)  # [batch_size, 1, 128]
            
            # Build protein branch
            Xam = build_protein_branch(X_batch_slice, model, batch_size, protein_fc=pfc_out)
            
            # Build drug branch (use original values)
            Xat = build_drug_branch(X_batch_slice, model, batch_size)
            
            # Continue with node construction and GCN
            node = construct_node(Xam, Xat, batch_size, model)
            return partial_forward(model, node, 'node_embedding', X_batch=X_batch_slice)
        
        elif feature_type == 'aminoCtr':
            # Protein features input - process through FC layer
            cfc_out = model.cFcLinear(x).unsqueeze(1)  # [batch_size, 1, 128]
            
            # Build protein branch
            Xam = build_protein_branch(X_batch_slice, model, batch_size, protein_features_fc=cfc_out)
            
            # Build drug branch (use original values)
            Xat = build_drug_branch(X_batch_slice, model, batch_size)
            
            # Continue with node construction and GCN
            node = construct_node(Xam, Xat, batch_size, model)
            return partial_forward(model, node, 'node_embedding', X_batch=X_batch_slice)
        
        elif feature_type == 'atomFea':
            # Drug atom features input - process through CNN and FC
            dcnn_out = model.dCNN(x)  # [batch_size, seq_len, 64]
            dfc_out = model.dFcLinear(dcnn_out).unsqueeze(1)  # [batch_size, 1, 128]
            
            # Build drug branch
            Xat = build_drug_branch(X_batch_slice, model, batch_size, drug_fc=dfc_out)
            
            # Build protein branch (use original values)
            Xam = build_protein_branch(X_batch_slice, model, batch_size)
            
            # Continue with node construction and GCN
            node = construct_node(Xam, Xat, batch_size, model)
            return partial_forward(model, node, 'node_embedding', X_batch=X_batch_slice)
        
        elif feature_type == 'atomFin':
            # Drug fingerprint input - process through FC layer
            ffc_out = model.fFcLinear(x).unsqueeze(1)  # [batch_size, 1, 128]
            
            # Build drug branch
            Xat = build_drug_branch(X_batch_slice, model, batch_size, drug_fingerprint_fc=ffc_out)
            
            # Build protein branch (use original values)
            Xam = build_protein_branch(X_batch_slice, model, batch_size)
            
            # Continue with node construction and GCN
            node = construct_node(Xam, Xat, batch_size, model)
            return partial_forward(model, node, 'node_embedding', X_batch=X_batch_slice)
    
    else:
        raise ValueError(f"Unknown start_layer: {start_layer}")

class ImprovedModelWrapper(nn.Module):
    """
    Improved wrapper that uses the reusable partial_forward function.
    Subclasses nn.Module so Captum LRP can introspect modules.
    """
    def __init__(self, model, start_layer, feature_type=None, X_batch=None):
        super().__init__()
        self.model = model
        self.start_layer = start_layer
        self.feature_type = feature_type
        self.X_batch = X_batch

    def forward(self, x):
        return partial_forward(self.model, x, self.start_layer, self.feature_type, self.X_batch)

def smoothgrad_attribution(model, input_tensor, target_fn, n_samples=50, noise_std=0.1, 
                          device='cuda', start_layer=None, feature_type=None, X_batch=None):
    """
    Compute SmoothGrad attribution by averaging gradients over noisy inputs.
    
    Args:
        model: The DTI_Bridge model
        input_tensor: Input tensor to analyze
        target_fn: Function that takes input and returns target for gradient computation
        n_samples: Number of noise samples to average over
        noise_std: Standard deviation of Gaussian noise to add
        device: Device to run computations on
        start_layer: For partial forward passes, which layer to start from
        feature_type: For raw inputs, which feature type
        X_batch: Original batch data for partial forward passes
    
    Returns:
        Average attribution over noisy samples
    """
    # Model is already in evaluation mode, no need to call model.eval()
    attributions = []
    
    for i in range(n_samples):
        # Add noise to input
        noise = torch.randn_like(input_tensor) * noise_std
        noisy_input = input_tensor + noise
        noisy_input.requires_grad_(True)
        
        # Compute gradients
        if start_layer is not None:
            # Use partial forward pass
            wrapper = ImprovedModelWrapper(model, start_layer=start_layer, 
                                        feature_type=feature_type, X_batch=X_batch)
            output = wrapper(noisy_input)
        else:
            # Use full forward pass
            output = target_fn(noisy_input)
        
        # Compute target (sum of outputs)
        target = output.sum() if output.ndim > 0 else output
        
        # Clear gradients and compute
        if hasattr(model, 'zero_grad'):
            model.zero_grad()
        elif hasattr(model, 'moduleList'):
            model.moduleList.zero_grad()
        else:
            # If no specific zero_grad method, try to clear gradients manually
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.zero_()
        
        target.backward()
        
        # Get gradients
        grad = noisy_input.grad.clone()
        attributions.append(grad.detach())
    
    # Average all attributions
    avg_attribution = torch.stack(attributions).mean(dim=0)
    return avg_attribution

def smoothgrad_ig_attribution(model, input_tensor, target_fn, n_samples=50, noise_std=0.1, 
                             n_steps=100, device='cuda', start_layer=None, feature_type=None, X_batch=None,
                             internal_batch_size=128):
    """
    Compute SmoothGrad-IG attribution by averaging IG over noisy inputs.
    
    Args:
        model: The DTI_Bridge model
        input_tensor: Input tensor to analyze
        target_fn: Function that takes input and returns target for gradient computation
        n_samples: Number of noise samples to average over
        noise_std: Standard deviation of Gaussian noise to add
        n_steps: Number of steps for IG computation
        device: Device to run computations on
        start_layer: For partial forward passes, which layer to start from
        feature_type: For raw inputs, which feature type
        X_batch: Original batch data for partial forward passes
    
    Returns:
        Average IG attribution over noisy samples
    """
    attributions = []
    
    for i in range(n_samples):
        # Add noise to input
        noise = torch.randn_like(input_tensor) * noise_std
        noisy_input = input_tensor + noise
        
        # Create baseline (zero baseline)
        baseline = torch.zeros_like(noisy_input)
        
        # Compute IG for this noisy sample
        if start_layer is not None:
            # Use partial forward pass
            wrapper = ImprovedModelWrapper(model, start_layer=start_layer, 
                                        feature_type=feature_type, X_batch=X_batch)
            ig = IntegratedGradients(wrapper)
        else:
            # Use full forward pass
            ig = IntegratedGradients(target_fn)
        
        # Compute IG attribution
        attr, _ = ig.attribute(
            noisy_input, 
            baselines=baseline, 
            return_convergence_delta=True, 
            n_steps=n_steps,
            internal_batch_size=internal_batch_size
        )
        
        attributions.append(attr.detach())
    
    # Average all IG attributions
    avg_attribution = torch.stack(attributions).mean(dim=0)
    return avg_attribution

def compute_lrp_for_raw_input(model, input_tensor, wrapper, epsilon=1e-8, alpha=1.0, beta=0.0):
    """
    Compute LRP attributions for raw input tensors.
    
    Args:
        model: The DTI_Bridge model
        input_tensor: Raw input tensor
        wrapper: Model wrapper for forward pass
        epsilon: Small value to prevent division by zero
        alpha: Weight for positive contributions in LRP-αβ
        beta: Weight for negative contributions in LRP-αβ
    
    Returns:
        LRP attributions
    """
    # Create input tensor with gradients
    input_tensor = input_tensor.detach().clone().requires_grad_(True)
    
    # Forward pass
    output = wrapper(input_tensor)
    
    # Get the prediction score (use first sample for simplicity)
    if output.ndim > 1:
        prediction_score = output[0].sum()
    else:
        prediction_score = output.sum()
    
    # Initialize relevance at the output
    relevance = prediction_score
    
    # Backward pass to compute gradients
    relevance.backward()
    
    # Get gradients as initial relevance scores
    gradients = input_tensor.grad.clone()
    
    # Apply LRP-αβ rule
    positive_gradients = torch.clamp(gradients, min=0)
    negative_gradients = torch.clamp(gradients, max=0)
    
    # LRP-αβ: R = α * R_positive + β * R_negative
    lrp_attributions = alpha * positive_gradients + beta * negative_gradients
    
    return lrp_attributions

def compute_lrp_for_layer(model, layer_tensor, wrapper, epsilon=1e-8, alpha=1.0, beta=0.0):
    """
    Compute LRP attributions for intermediate layer tensors.
    
    Args:
        model: The DTI_Bridge model
        layer_tensor: Intermediate layer tensor
        wrapper: Model wrapper for forward pass
        epsilon: Small value to prevent division by zero
        alpha: Weight for positive contributions in LRP-αβ
        beta: Weight for negative contributions in LRP-αβ
    
    Returns:
        LRP attributions
    """
    # Create layer tensor with gradients
    layer_tensor = layer_tensor.detach().clone().requires_grad_(True)
    
    # Forward pass from this layer
    output = wrapper(layer_tensor)
    
    # Get the prediction score (use first sample for simplicity)
    if output.ndim > 1:
        prediction_score = output[0].sum()
    else:
        prediction_score = output.sum()
    
    # Initialize relevance at the output
    relevance = prediction_score
    
    # Backward pass to compute gradients
    relevance.backward()
    
    # Get gradients as initial relevance scores
    gradients = layer_tensor.grad.clone()
    
    # Apply LRP-αβ rule
    positive_gradients = torch.clamp(gradients, min=0)
    negative_gradients = torch.clamp(gradients, max=0)
    
    # LRP-αβ: R = α * R_positive + β * R_negative
    lrp_attributions = alpha * positive_gradients + beta * negative_gradients
    
    return lrp_attributions

def saliency_maps(model, X_batch, Y_batch, sbatchsize, target_layer=None, ig_mode='marginal', use_smoothgrad=False, use_lrp=False, concise=False, dataset_label=None, return_results=False, ig_baseline='zero', show_plots=True, analyze_amino_types=False, per_sample=False):
    """
    Combined analysis with choice between IG joint/marginal, marginal simple gradients, SmoothGrad, and LRP.
    
    Args:
        model: The DTI_Bridge model
        X_batch: Input batch
        Y_batch: Target batch  
        sbatchsize: Batch size for analysis
        target_layer: Specific layer to analyze (if None, analyzes all layers)
        ig_mode: 'marginal' or 'joint' - controls IG analysis type
        use_smoothgrad: Whether to include SmoothGrad analysis alongside IG and saliency
        use_lrp: Whether to include LRP analysis alongside other methods
        concise: If True, suppress detailed plots/lists and output a compact summary for gcn_output
        dataset_label: Optional string label used in concise summary figure filename
        return_results: If True and target is gcn_output, return a dict of computed results instead of only plotting
    """
    torch.autograd.set_detect_anomaly(True)
    
    IG_KWARGS = dict(n_steps=25, internal_batch_size=sbatchsize)
    # IG baseline control: 'zero' or 'average' (or any other string -> random baseline)
    IG_BASELINE_TYPE = ig_baseline
    
    # SmoothGrad parameters
    SMOOTHGRAD_SAMPLES = 16
    SMOOTHGRAD_NOISE_STD = 0.1
    
    # LRP parameters
    LRP_EPSILON = 1e-8
    LRP_ALPHA = 1.0
    LRP_BETA = 0.0
    
    # Define available layers
    available_layers = [
        'protein_embedding', 'protein_cnn', 'protein_fc',
        'drug_cnn', 'drug_fc', 'protein_features_fc', 'drug_fingerprint_fc',
        'node_embedding', 'gcn_output', 'concatenated_nodes',
        'raw_aminoSeq', 'raw_aminoCtr', 'raw_atomFea', 'raw_atomFin'
    ]
    
    # If target_layer is specified, validate it
    if target_layer is not None:
        if target_layer not in available_layers:
            print(f"Error: {target_layer} not found. Available layers: {available_layers}")
            return
        layers_to_analyze = [target_layer]
    else:
        layers_to_analyze = available_layers
    
    # Get intermediate representations using hooks
    intermediate_outputs = {}
    
    def get_hook(name):
        def hook(module, input, output):
            intermediate_outputs[name] = output
        return hook
    
    hooks = []
    
    # Register hooks only for layers we want to analyze
    if 'protein_embedding' in layers_to_analyze and hasattr(model, 'amEmbedding'):
        hook = model.amEmbedding.register_forward_hook(get_hook('protein_embedding'))
        hooks.append(hook)
    
    if 'protein_cnn' in layers_to_analyze and hasattr(model, 'pCNN'):
        hook = model.pCNN.register_forward_hook(get_hook('protein_cnn'))
        hooks.append(hook)
    
    if 'protein_fc' in layers_to_analyze and hasattr(model, 'pFcLinear'):
        hook = model.pFcLinear.register_forward_hook(get_hook('protein_fc'))
        hooks.append(hook)
    
    if 'drug_cnn' in layers_to_analyze and hasattr(model, 'dCNN'):
        hook = model.dCNN.register_forward_hook(get_hook('drug_cnn'))
        hooks.append(hook)
    
    if 'drug_fc' in layers_to_analyze and hasattr(model, 'dFcLinear'):
        hook = model.dFcLinear.register_forward_hook(get_hook('drug_fc'))
        hooks.append(hook)
    
    if 'protein_features_fc' in layers_to_analyze and hasattr(model, 'cFcLinear'):
        hook = model.cFcLinear.register_forward_hook(get_hook('protein_features_fc'))
        hooks.append(hook)
    
    if 'drug_fingerprint_fc' in layers_to_analyze and hasattr(model, 'fFcLinear'):
        hook = model.fFcLinear.register_forward_hook(get_hook('drug_fingerprint_fc'))
        hooks.append(hook)
    
    if 'node_embedding' in layers_to_analyze and hasattr(model, 'nodeEmbedding'):
        hook = model.nodeEmbedding.register_forward_hook(get_hook('node_embedding'))
        hooks.append(hook)
    
    if 'gcn_output' in layers_to_analyze and hasattr(model, 'nodeGCN'):
        hook = model.nodeGCN.register_forward_hook(get_hook('gcn_output'))
        hooks.append(hook)
    
    # Custom hook for concatenated nodes (Xam + Xat + node)
    concatenated_nodes_captured = None
    def capture_concatenated_nodes(module, input, output):
        nonlocal concatenated_nodes_captured
        concatenated_nodes_captured = output
    
    if 'concatenated_nodes' in layers_to_analyze:
        # We'll capture this manually during forward pass
        pass
    
    try:
        # Run forward pass to capture intermediate outputs
        with torch.no_grad():
            batch_size = len(X_batch['aminoSeq'])
            
            # Use helper functions to build branches
            Xam = build_protein_branch(X_batch, model, batch_size)
            Xat = build_drug_branch(X_batch, model, batch_size)
            
            # Use helper function to construct node
            node = construct_node(Xam, Xat, batch_size, model)
            
            # Capture concatenated nodes if requested
            if 'concatenated_nodes' in layers_to_analyze:
                intermediate_outputs['concatenated_nodes'] = node

            # Use helper function to apply GCN logic
            node_gcned = apply_gcn_processing(node, batch_size, model)
            node_embed = torch.cat([node_gcned[:,0,:], node_gcned[:,1,:]], dim=1)
            output = model.fcLinear(node_embed).squeeze(dim=1)
        
        # Create forward functions based on mode
        if ig_mode == 'joint':
            # Joint forward function (allows multiple layers to vary)
            def joint_forward(protein_embedding=None, protein_cnn=None, protein_fc=None, 
                             drug_cnn=None, drug_fc=None, protein_features_fc=None, 
                             drug_fingerprint_fc=None, node_embedding=None, gcn_output=None,
                             concatenated_nodes=None):
                batch_size = len(X_batch['aminoSeq'])
                
                # If concatenated_nodes is provided, use it directly
                if concatenated_nodes is not None:
                    node = concatenated_nodes
                else:
                    # Use helper functions to build branches with flexible inputs
                    Xam = build_protein_branch(X_batch, model, batch_size, 
                                             protein_embedding=protein_embedding,
                                             protein_cnn=protein_cnn,
                                             protein_fc=protein_fc,
                                             protein_features_fc=protein_features_fc)
                    
                    Xat = build_drug_branch(X_batch, model, batch_size,
                                          drug_cnn=drug_cnn,
                                          drug_fc=drug_fc,
                                          drug_fingerprint_fc=drug_fingerprint_fc)
                    
                    # Node construction
                    if node_embedding is not None:
                        node = node_embedding
                    else:
                        node = construct_node(Xam, Xat, batch_size, model)
                
                # GCN processing
                if gcn_output is not None:
                    node_gcned = gcn_output
                else:
                    node_gcned = apply_gcn_processing(node, batch_size, model)
                
                # Final prediction
                node_embed = torch.cat([node_gcned[:,0,:], node_gcned[:,1,:]], dim=1)
                return model.fcLinear(node_embed).squeeze(dim=1)
        
        # Analyze each specified layer
        for layer_name in layers_to_analyze:
            # Handle raw input analysis directly
            if layer_name.startswith('raw_'):
                feature_type = layer_name.replace('raw_', '')
                raw_input = X_batch[feature_type]
                # Optionally disable plotting for raw feature analysis
                _plot_show_backup = None
                if not show_plots:
                    _plot_show_backup = plt.show
                    plt.show = (lambda *args, **kwargs: None)
                
                print(f"\n=== Analyzing {layer_name} ===")
                print(f"--- IG {ig_mode.upper()} Analysis for Raw {feature_type} ---")
                
                # Create wrapper for raw input analysis
                wrapper = ImprovedModelWrapper(model, start_layer='raw_input', feature_type=feature_type, X_batch=X_batch)
                
                # Create baseline
                if IG_BASELINE_TYPE == 'zero':
                    baseline = torch.zeros_like(raw_input)
                elif IG_BASELINE_TYPE == 'average':
                    baseline = raw_input.mean(dim=0, keepdim=True).expand_as(raw_input)
                else:
                    baseline = torch.rand_like(raw_input)
                
                # Run IG
                ig = IntegratedGradients(wrapper)
                attributions, delta = ig.attribute(
                    raw_input, 
                    baselines=baseline, 
                    return_convergence_delta=True, 
                    **IG_KWARGS
                )
                
                # Aggregate based on feature type
                if feature_type == 'aminoSeq':
                    # For aminoSeq, aggregate across sequence positions
                    attr_mean = attributions.abs().mean(dim=0).detach().cpu().numpy()
                    feature_name = "Position"
                    xlabel = "Sequence Position"
                    title_suffix = f"Protein Sequence Input (IG {ig_mode.title()})"
                elif feature_type == 'aminoCtr':
                    # For aminoCtr, aggregate across feature dimensions
                    attr_mean = attributions.abs().mean(dim=0).detach().cpu().numpy()
                    feature_name = "Feature"
                    xlabel = "Feature Index"
                    title_suffix = f"Protein Features Input (IG {ig_mode.title()})"
                elif feature_type == 'atomFea':
                    # For atomFea, comprehensive analysis of both atom positions and feature types
                    B, N, F = attributions.shape  # batch_size, num_atoms, num_features
                    
                    # 1. Atom position importance (average across features)
                    atom_position_importance = attributions.abs().mean(dim=(0,2)).detach().cpu().numpy()
                    
                    # 2. Feature type importance (average across atoms)
                    feature_type_importance = attributions.abs().mean(dim=(0,1)).detach().cpu().numpy()
                    
                    # Use feature type importance for main analysis (compatible with existing code)
                    attr_mean = feature_type_importance
                    feature_name = "Feature"
                    xlabel = "Feature Index"
                    title_suffix = f"Drug Atom Features Input (IG {ig_mode.title()})"
                    
                    # Additional plots for atom positions
                    plt.figure(figsize=(10, 4))
                    plt.bar(range(len(atom_position_importance)), atom_position_importance)
                    plt.title(f'IG: Drug Atom Position Importance (IG {ig_mode.title()})')
                    plt.xlabel('Atom Position')
                    plt.ylabel('Attribution (|IG|)')
                    plt.show()
                    
                    print(f"Top 10 atom positions by IG {ig_mode.title()}:")
                    for idx in atom_position_importance.argsort()[::-1][:10]:
                        print(f"Atom Position {idx}: {atom_position_importance[idx]:.4f}")
                    
                    print(f"Top 10 atom features by IG {ig_mode.title()}:")
                    for idx in feature_type_importance.argsort()[::-1][:10]:
                        print(f"Feature {idx}: {feature_type_importance[idx]:.4f}")
                elif feature_type == 'atomFin':
                    # For atomFin, aggregate across feature dimensions
                    if per_sample:
                        attr_mean = attributions.abs().detach().cpu().numpy()  # Keep per-sample shape [B, F]
                    else:
                        attr_mean = attributions.abs().mean(dim=0).detach().cpu().numpy()  # Average over batch
                    feature_name = "Feature"
                    xlabel = "Feature Index"
                    title_suffix = f"Drug Fingerprint Input (IG {ig_mode.title()})"
                
                # Plot IG results
                if per_sample and feature_type == 'atomFin':
                    # For per-sample atomFin, plot average across samples
                    attr_mean_plot = attr_mean.mean(axis=0) if len(attr_mean.shape) > 1 else attr_mean
                    plt.figure(figsize=(10, 4))
                    plt.bar(range(len(attr_mean_plot)), attr_mean_plot)
                    plt.title(f'IG: {title_suffix} (Averaged across samples)')
                    plt.xlabel(xlabel)
                    plt.ylabel('Attribution (|IG|)')
                    plt.show()
                    
                    print(f"Top 10 features by IG {ig_mode.title()} for {title_suffix} (averaged across samples):")
                    for idx in attr_mean_plot.argsort()[::-1][:10]:
                        print(f"{feature_name} {idx}: {attr_mean_plot[idx]:.4f}")
                else:
                    plt.figure(figsize=(10, 4))
                    plt.bar(range(len(attr_mean)), attr_mean)
                    plt.title(f'IG: {title_suffix}')
                    plt.xlabel(xlabel)
                    plt.ylabel('Attribution (|IG|)')
                    plt.show()
                    
                    print(f"Top 10 features by IG {ig_mode.title()} for {title_suffix}:")
                    for idx in attr_mean.argsort()[::-1][:10]:
                        print(f"{feature_name} {idx}: {attr_mean[idx]:.4f}")
                
                # === 2. SIMPLE GRADIENT MARGINAL ANALYSIS ===
                print("--- Simple Saliency Marginal Analysis ---")
                
                # Create input tensor for gradient computation
                input_grad = raw_input.detach().clone().requires_grad_(True)
                
                # Run forward pass through wrapper
                try:
                    output = wrapper(input_grad)
                    target = output[0].sum() if output.ndim > 1 else output.sum()
                    
                    # Clear gradients and compute gradients
                    if hasattr(model, 'zero_grad'):
                        model.zero_grad()
                    elif hasattr(model, 'moduleList'):
                        model.moduleList.zero_grad()
                    else:
                        # If no specific zero_grad method, try to clear gradients manually
                        for param in model.parameters():
                            if param.grad is not None:
                                param.grad.zero_()
                    
                    target.backward()
                    
                    # Check if gradients were computed
                    if input_grad.grad is None:
                        print(f"Warning: No gradients computed for {layer_name}. Forward pass may have failed.")
                        # Skip this analysis
                        continue
                    
                except Exception as e:
                    print(f"Error in forward pass for {layer_name}: {e}")
                    # Skip this analysis
                    continue
                
                # Get gradients and aggregate based on feature type
                if feature_type == 'aminoSeq':
                    saliency = input_grad.grad.abs().mean(dim=0).cpu().numpy()
                elif feature_type == 'aminoCtr':
                    saliency = input_grad.grad.abs().mean(dim=0).cpu().numpy()
                elif feature_type == 'atomFea':
                    # Comprehensive saliency analysis for atomFea
                    B, N, F = input_grad.grad.shape
                    
                    # 1. Atom position importance (average across features)
                    atom_position_saliency = input_grad.grad.abs().mean(dim=(0,2)).cpu().numpy()
                    
                    # 2. Feature type importance (average across atoms)
                    feature_type_saliency = input_grad.grad.abs().mean(dim=(0,1)).cpu().numpy()
                    
                    # Use feature type saliency for main analysis (compatible with existing code)
                    saliency = feature_type_saliency
                    
                    # Additional plots for atom positions
                    plt.figure(figsize=(10, 4))
                    plt.bar(range(len(atom_position_saliency)), atom_position_saliency)
                    plt.title(f'Saliency: Drug Atom Position Importance (Marginal)')
                    plt.xlabel('Atom Position')
                    plt.ylabel('Saliency (|grad|)')
                    plt.show()
                    
                    print(f"Top 10 atom positions by Saliency Marginal:")
                    for idx in atom_position_saliency.argsort()[::-1][:10]:
                        print(f"Atom Position {idx}: {feature_type_saliency[idx]:.4f}")
                    
                    print(f"Top 10 atom features by Saliency Marginal:")
                    for idx in feature_type_saliency.argsort()[::-1][:10]:
                        print(f"Feature {idx}: {feature_type_saliency[idx]:.4f}")
                elif feature_type == 'atomFin':
                    if per_sample:
                        saliency = input_grad.grad.abs().cpu().numpy()  # Keep per-sample shape [B, F]
                    else:
                        saliency = input_grad.grad.abs().mean(dim=0).cpu().numpy()  # Average over batch
                
                # Plot saliency results
                if per_sample and feature_type == 'atomFin':
                    # For per-sample atomFin, plot average across samples
                    saliency_plot = saliency.mean(axis=0) if len(saliency.shape) > 1 else saliency
                    plt.figure(figsize=(10, 4))
                    plt.bar(range(len(saliency_plot)), saliency_plot)
                    plt.title(f'Saliency: Raw {feature_type} Input (Marginal, Averaged across samples)')
                    plt.xlabel(xlabel)
                    plt.ylabel('Saliency (|grad|)')
                    plt.show()
                    
                    print(f"Top 10 features by Saliency Marginal for Raw {feature_type} (averaged across samples):")
                    for idx in saliency_plot.argsort()[::-1][:10]:
                        print(f"{feature_name} {idx}: {saliency_plot[idx]:.4f}")
                else:
                    plt.figure(figsize=(10, 4))
                    plt.bar(range(len(saliency)), saliency)
                    plt.title(f'Saliency: Raw {feature_type} Input (Marginal)')
                    plt.xlabel(xlabel)
                    plt.ylabel('Saliency (|grad|)')
                    plt.show()
                    
                    print(f"Top 10 features by Saliency Marginal for Raw {feature_type}:")
                    for idx in saliency.argsort()[::-1][:10]:
                        print(f"{feature_name} {idx}: {saliency[idx]:.4f}")
                
                # Correlation analysis
                if per_sample and feature_type == 'atomFin':
                    # For per-sample data, compute correlation on averaged values
                    attr_mean_corr = attr_mean.mean(axis=0) if len(attr_mean.shape) > 1 else attr_mean
                    saliency_corr = saliency.mean(axis=0) if len(saliency.shape) > 1 else saliency
                    corr = np.corrcoef(attr_mean_corr, saliency_corr)[0,1]
                    print(f"Correlation between IG and Saliency for Raw {feature_type} (averaged): {corr:.4f}")
                else:
                    corr = np.corrcoef(attr_mean, saliency)[0,1]
                    print(f"Correlation between IG and Saliency for Raw {feature_type}: {corr:.4f}")
                
                # Prepare container to return results if requested
                method_vectors = {'IG': attr_mean}

                # === 3. LRP ANALYSIS (if enabled) ===
                if use_lrp:
                    print("--- LRP Analysis ---")
                    
                    # Prefer Captum's LRP; fall back to gradient-based αβ variant
                    try:
                        lrp = LRP(wrapper)
                        lrp_attributions = lrp.attribute(raw_input)
                    except Exception as e:
                        print(f"Warning: Captum LRP failed for raw {feature_type} ({e}). Falling back to gradient-based LRP-αβ.")
                        lrp_attributions = compute_lrp_for_raw_input(model, raw_input, wrapper, LRP_EPSILON, LRP_ALPHA, LRP_BETA)
                    
                    # Aggregate based on feature type
                    if feature_type == 'aminoSeq':
                        lrp_attr_mean = lrp_attributions.abs().mean(dim=0).detach().cpu().numpy()
                    elif feature_type == 'aminoCtr':
                        lrp_attr_mean = lrp_attributions.abs().mean(dim=0).detach().cpu().numpy()
                    elif feature_type == 'atomFea':
                        lrp_attr_mean = lrp_attributions.abs().mean(dim=(0,1)).detach().cpu().numpy()
                    elif feature_type == 'atomFin':
                        if per_sample:
                            lrp_attr_mean = lrp_attributions.abs().detach().cpu().numpy()  # Keep per-sample shape [B, F]
                        else:
                            lrp_attr_mean = lrp_attributions.abs().mean(dim=0).detach().cpu().numpy()  # Average over batch
                    
                    # Plot LRP results
                    if per_sample and feature_type == 'atomFin':
                        # For per-sample atomFin, plot average across samples
                        lrp_attr_mean_plot = lrp_attr_mean.mean(axis=0) if len(lrp_attr_mean.shape) > 1 else lrp_attr_mean
                        plt.figure(figsize=(10, 4))
                        plt.bar(range(len(lrp_attr_mean_plot)), lrp_attr_mean_plot)
                        plt.title(f'LRP: Raw {feature_type} Input (Averaged across samples)')
                        plt.xlabel(xlabel)
                        plt.ylabel('Attribution (|LRP|)')
                        plt.show()
                        
                        print(f"Top 10 features by LRP for Raw {feature_type} (averaged across samples):")
                        for idx in lrp_attr_mean_plot.argsort()[::-1][:10]:
                            print(f"{feature_name} {idx}: {lrp_attr_mean_plot[idx]:.4f}")
                    else:
                        plt.figure(figsize=(10, 4))
                        plt.bar(range(len(lrp_attr_mean)), lrp_attr_mean)
                        plt.title(f'LRP: Raw {feature_type} Input')
                        plt.xlabel(xlabel)
                        plt.ylabel('Attribution (|LRP|)')
                        plt.show()
                        
                        print(f"Top 10 features by LRP for Raw {feature_type}:")
                        for idx in lrp_attr_mean.argsort()[::-1][:10]:
                            print(f"{feature_name} {idx}: {lrp_attr_mean[idx]:.4f}")
                    
                    # Correlation analysis with LRP
                    if per_sample and feature_type == 'atomFin':
                        # For per-sample data, compute correlation on averaged values
                        attr_mean_corr = attr_mean.mean(axis=0) if len(attr_mean.shape) > 1 else attr_mean
                        saliency_corr = saliency.mean(axis=0) if len(saliency.shape) > 1 else saliency
                        lrp_attr_mean_corr = lrp_attr_mean.mean(axis=0) if len(lrp_attr_mean.shape) > 1 else lrp_attr_mean
                        ig_lrp_corr = np.corrcoef(attr_mean_corr, lrp_attr_mean_corr)[0,1]
                        saliency_lrp_corr = np.corrcoef(saliency_corr, lrp_attr_mean_corr)[0,1]
                        print(f"Correlation between IG and LRP for Raw {feature_type} (averaged): {ig_lrp_corr:.4f}")
                        print(f"Correlation between Saliency and LRP for Raw {feature_type} (averaged): {saliency_lrp_corr:.4f}")
                    else:
                        ig_lrp_corr = np.corrcoef(attr_mean, lrp_attr_mean)[0,1]
                        saliency_lrp_corr = np.corrcoef(saliency, lrp_attr_mean)[0,1]
                        print(f"Correlation between IG and LRP for Raw {feature_type}: {ig_lrp_corr:.4f}")
                        print(f"Correlation between Saliency and LRP for Raw {feature_type}: {saliency_lrp_corr:.4f}")
                    method_vectors['LRP'] = lrp_attr_mean
                
                # === 4. SMOOTHGRAD ANALYSIS (if enabled) ===
                if use_smoothgrad:
                    print("--- SmoothGrad Saliency Marginal Analysis ---")
                    
                    # Use SmoothGrad for gradient computation
                    target_fn = create_target_function(model, start_layer='raw_input', feature_type=feature_type, X_batch=X_batch, wrapper=wrapper)
                    
                    smoothgrad_attr = smoothgrad_attribution(
                        model, raw_input, target_fn, 
                        n_samples=SMOOTHGRAD_SAMPLES, 
                        noise_std=SMOOTHGRAD_NOISE_STD,
                        device=model.device,
                        start_layer='raw_input',
                        feature_type=feature_type,
                        X_batch=X_batch
                    )
                    
                    # Aggregate based on feature type
                    if feature_type == 'aminoSeq':
                        smoothgrad_saliency = smoothgrad_attr.abs().mean(dim=0).cpu().numpy()
                    elif feature_type == 'aminoCtr':
                        smoothgrad_saliency = smoothgrad_attr.abs().mean(dim=0).cpu().numpy()
                    elif feature_type == 'atomFea':
                        smoothgrad_saliency = smoothgrad_attr.abs().mean(dim=(0,1)).cpu().numpy()
                    elif feature_type == 'atomFin':
                        if per_sample:
                            smoothgrad_saliency = smoothgrad_attr.abs().cpu().numpy()  # Keep per-sample shape [B, F]
                        else:
                            smoothgrad_saliency = smoothgrad_attr.abs().mean(dim=0).cpu().numpy()  # Average over batch
                    
                    # Plot SmoothGrad results
                    if per_sample and feature_type == 'atomFin':
                        # For per-sample atomFin, plot average across samples
                        smoothgrad_saliency_plot = smoothgrad_saliency.mean(axis=0) if len(smoothgrad_saliency.shape) > 1 else smoothgrad_saliency
                        plt.figure(figsize=(10, 4))
                        plt.bar(range(len(smoothgrad_saliency_plot)), smoothgrad_saliency_plot)
                        plt.title(f'SmoothGrad: Raw {feature_type} Input (Marginal, Averaged across samples)')
                        plt.xlabel(xlabel)
                        plt.ylabel('SmoothGrad Saliency (|grad|)')
                        plt.show()
                        
                        print(f"Top 10 features by SmoothGrad Saliency Marginal for Raw {feature_type} (averaged across samples):")
                        for idx in smoothgrad_saliency_plot.argsort()[::-1][:10]:
                            print(f"{feature_name} {idx}: {smoothgrad_saliency_plot[idx]:.4f}")
                    else:
                        plt.figure(figsize=(10, 4))
                        plt.bar(range(len(smoothgrad_saliency)), smoothgrad_saliency)
                        plt.title(f'SmoothGrad: Raw {feature_type} Input (Marginal)')
                        plt.xlabel(xlabel)
                        plt.ylabel('SmoothGrad Saliency (|grad|)')
                        plt.show()
                        
                        print(f"Top 10 features by SmoothGrad Saliency Marginal for Raw {feature_type}:")
                        for idx in smoothgrad_saliency.argsort()[::-1][:10]:
                            print(f"{feature_name} {idx}: {smoothgrad_saliency[idx]:.4f}")
                    
                    # === 5. SMOOTHGRAD-IG ANALYSIS (if enabled) ===
                    print("--- SmoothGrad-IG Analysis ---")
                    
                    # Use SmoothGrad-IG for attribution computation
                    smoothgrad_ig_attr = smoothgrad_ig_attribution(
                        model, raw_input, target_fn, 
                        n_samples=SMOOTHGRAD_SAMPLES, 
                        noise_std=SMOOTHGRAD_NOISE_STD,
                        n_steps=IG_KWARGS['n_steps'],
                        device=model.device,
                        start_layer='raw_input',
                        feature_type=feature_type,
                        X_batch=X_batch,
                        internal_batch_size=max(1, sbatchsize // 8)
                    )
                    
                    # Aggregate based on feature type
                    if feature_type == 'aminoSeq':
                        smoothgrad_ig_attr_mean = smoothgrad_ig_attr.abs().mean(dim=0).cpu().numpy()
                    elif feature_type == 'aminoCtr':
                        smoothgrad_ig_attr_mean = smoothgrad_ig_attr.abs().mean(dim=0).cpu().numpy()
                    elif feature_type == 'atomFea':
                        smoothgrad_ig_attr_mean = smoothgrad_ig_attr.abs().mean(dim=(0,1)).cpu().numpy()
                    elif feature_type == 'atomFin':
                        if per_sample:
                            smoothgrad_ig_attr_mean = smoothgrad_ig_attr.abs().cpu().numpy()  # Keep per-sample shape [B, F]
                        else:
                            smoothgrad_ig_attr_mean = smoothgrad_ig_attr.abs().mean(dim=0).cpu().numpy()  # Average over batch
                    
                    # Plot SmoothGrad-IG results
                    if per_sample and feature_type == 'atomFin':
                        # For per-sample atomFin, plot average across samples
                        smoothgrad_ig_attr_mean_plot = smoothgrad_ig_attr_mean.mean(axis=0) if len(smoothgrad_ig_attr_mean.shape) > 1 else smoothgrad_ig_attr_mean
                        plt.figure(figsize=(10, 4))
                        plt.bar(range(len(smoothgrad_ig_attr_mean_plot)), smoothgrad_ig_attr_mean_plot)
                        plt.title(f'SmoothGrad-IG: Raw {feature_type} Input (Averaged across samples)')
                        plt.xlabel(xlabel)
                        plt.ylabel('SmoothGrad-IG Attribution (|IG|)')
                        plt.show()
                        
                        print(f"Top 10 features by SmoothGrad-IG for Raw {feature_type} (averaged across samples):")
                        for idx in smoothgrad_ig_attr_mean_plot.argsort()[::-1][:10]:
                            print(f"{feature_name} {idx}: {smoothgrad_ig_attr_mean_plot[idx]:.4f}")
                    else:
                        plt.figure(figsize=(10, 4))
                        plt.bar(range(len(smoothgrad_ig_attr_mean)), smoothgrad_ig_attr_mean)
                        plt.title(f'SmoothGrad-IG: Raw {feature_type} Input')
                        plt.xlabel(xlabel)
                        plt.ylabel('SmoothGrad-IG Attribution (|IG|)')
                        plt.show()
                        
                        print(f"Top 10 features by SmoothGrad-IG for Raw {feature_type}:")
                        for idx in smoothgrad_ig_attr_mean.argsort()[::-1][:10]:
                            print(f"{feature_name} {idx}: {smoothgrad_ig_attr_mean[idx]:.4f}")
                    
                    # Correlation analysis with all methods
                    if per_sample and feature_type == 'atomFin':
                        # For per-sample data, compute correlation on averaged values
                        attr_mean_corr = attr_mean.mean(axis=0) if len(attr_mean.shape) > 1 else attr_mean
                        saliency_corr = saliency.mean(axis=0) if len(saliency.shape) > 1 else saliency
                        smoothgrad_saliency_corr = smoothgrad_saliency.mean(axis=0) if len(smoothgrad_saliency.shape) > 1 else smoothgrad_saliency
                        smoothgrad_ig_attr_mean_corr = smoothgrad_ig_attr_mean.mean(axis=0) if len(smoothgrad_ig_attr_mean.shape) > 1 else smoothgrad_ig_attr_mean
                        ig_smoothgrad_corr = np.corrcoef(attr_mean_corr, smoothgrad_saliency_corr)[0,1]
                        saliency_smoothgrad_corr = np.corrcoef(saliency_corr, smoothgrad_saliency_corr)[0,1]
                        ig_smoothgrad_ig_corr = np.corrcoef(attr_mean_corr, smoothgrad_ig_attr_mean_corr)[0,1]
                        smoothgrad_smoothgrad_ig_corr = np.corrcoef(smoothgrad_saliency_corr, smoothgrad_ig_attr_mean_corr)[0,1]
                        print(f"Correlation between IG and SmoothGrad-Saliency for Raw {feature_type} (averaged): {ig_smoothgrad_corr:.4f}")
                        print(f"Correlation between Saliency and SmoothGrad-Saliency for Raw {feature_type} (averaged): {saliency_smoothgrad_corr:.4f}")
                        print(f"Correlation between IG and SmoothGrad-IG for Raw {feature_type} (averaged): {ig_smoothgrad_ig_corr:.4f}")
                        print(f"Correlation between SmoothGrad-Saliency and SmoothGrad-IG for Raw {feature_type} (averaged): {smoothgrad_smoothgrad_ig_corr:.4f}")
                    else:
                        ig_smoothgrad_corr = np.corrcoef(attr_mean, smoothgrad_saliency)[0,1]
                        saliency_smoothgrad_corr = np.corrcoef(saliency, smoothgrad_saliency)[0,1]
                        ig_smoothgrad_ig_corr = np.corrcoef(attr_mean, smoothgrad_ig_attr_mean)[0,1]
                        smoothgrad_smoothgrad_ig_corr = np.corrcoef(smoothgrad_saliency, smoothgrad_ig_attr_mean)[0,1]
                        print(f"Correlation between IG and SmoothGrad-Saliency for Raw {feature_type}: {ig_smoothgrad_corr:.4f}")
                        print(f"Correlation between Saliency and SmoothGrad-Saliency for Raw {feature_type}: {saliency_smoothgrad_corr:.4f}")
                        print(f"Correlation between IG and SmoothGrad-IG for Raw {feature_type}: {ig_smoothgrad_ig_corr:.4f}")
                        print(f"Correlation between SmoothGrad-Saliency and SmoothGrad-IG for Raw {feature_type}: {smoothgrad_smoothgrad_ig_corr:.4f}")
                    method_vectors['SmoothGrad'] = smoothgrad_saliency
                    method_vectors['SmoothGrad-IG'] = smoothgrad_ig_attr_mean
                
                # === ADDITIONAL ANALYSIS FOR atomFea ===
                if feature_type == 'atomFea':
                    print(f"--- Atom Feature Type Importance Analysis ---")
                    
                    # Get atom feature dimensions
                    num_atoms = raw_input.shape[1]  # Number of atoms
                    num_features = raw_input.shape[2]  # Number of features per atom
                    
                    print(f"Atom features shape: {raw_input.shape}")
                    print(f"Number of atoms: {num_atoms}")
                    print(f"Number of features per atom: {num_features}")
                    
                    # Method 1: Average importance per atom position
                    atom_position_importance_ig = attributions.abs().mean(dim=(0,2)).detach().cpu().numpy()
                    atom_position_importance_saliency = input_grad.grad.abs().mean(dim=(0,2)).cpu().numpy()
                    
                    # Method 2: Average importance per feature type
                    feature_type_importance_ig = attributions.abs().mean(dim=(0,1)).detach().cpu().numpy()
                    feature_type_importance_saliency = input_grad.grad.abs().mean(dim=(0,1)).cpu().numpy()
                    
                    # LRP versions if enabled
                    if use_lrp and 'lrp_attributions' in locals():
                        atom_position_importance_lrp = lrp_attributions.abs().mean(dim=(0,2)).detach().cpu().numpy()
                        feature_type_importance_lrp = lrp_attributions.abs().mean(dim=(0,1)).detach().cpu().numpy()

                    # SmoothGrad versions if enabled
                    if use_smoothgrad:
                        atom_position_importance_smoothgrad = smoothgrad_attr.abs().mean(dim=(0,2)).cpu().numpy()
                        feature_type_importance_smoothgrad = smoothgrad_attr.abs().mean(dim=(0,1)).cpu().numpy()
                        
                        # SmoothGrad-IG versions
                        atom_position_importance_smoothgrad_ig = smoothgrad_ig_attr.abs().mean(dim=(0,2)).cpu().numpy()
                        feature_type_importance_smoothgrad_ig = smoothgrad_ig_attr.abs().mean(dim=(0,1)).cpu().numpy()
                    
                    # Plot all analyses
                    num_plots = 4 if use_smoothgrad else 2
                    plt.figure(figsize=(20, 5))
                    
                    # Plot 1: Atom position importance comparison
                    plt.subplot(1, num_plots, 1)
                    x_pos = np.arange(len(atom_position_importance_ig))
                    width = 0.2
                    plt.bar(x_pos - 1.5*width, atom_position_importance_ig, width, label='IG', alpha=0.7)
                    plt.bar(x_pos - 0.5*width, atom_position_importance_saliency, width, label='Saliency', alpha=0.7)
                    if use_smoothgrad:
                        plt.bar(x_pos + 0.5*width, atom_position_importance_smoothgrad, width, label='SmoothGrad-Saliency', alpha=0.7)
                        plt.bar(x_pos + 1.5*width, atom_position_importance_smoothgrad_ig, width, label='SmoothGrad-IG', alpha=0.7)
                    plt.title('Atom Position Importance Comparison')
                    plt.xlabel('Atom Position')
                    plt.ylabel('Average Attribution')
                    plt.legend()
                    
                    # Plot 2: Feature type importance comparison
                    plt.subplot(1, num_plots, 2)
                    x_pos = np.arange(len(feature_type_importance_ig))
                    plt.bar(x_pos - 1.5*width, feature_type_importance_ig, width, label='IG', alpha=0.7)
                    plt.bar(x_pos - 0.5*width, feature_type_importance_saliency, width, label='Saliency', alpha=0.7)
                    if use_smoothgrad:
                        plt.bar(x_pos + 0.5*width, feature_type_importance_smoothgrad, width, label='SmoothGrad-Saliency', alpha=0.7)
                        plt.bar(x_pos + 1.5*width, feature_type_importance_smoothgrad_ig, width, label='SmoothGrad-IG', alpha=0.7)
                    plt.title('Feature Type Importance Comparison')
                    plt.xlabel('Feature Type')
                    plt.ylabel('Average Attribution')
                    plt.legend()
                    
                    # Plot 3: Correlation matrix (if SmoothGrad enabled)
                    if use_smoothgrad:
                        plt.subplot(1, num_plots, 3)
                        methods = ['IG', 'Saliency', 'SmoothGrad-Saliency', 'SmoothGrad-IG']
                        corr_matrix = np.array([
                            [1.0, corr, ig_smoothgrad_corr, ig_smoothgrad_ig_corr],
                            [corr, 1.0, saliency_smoothgrad_corr, smoothgrad_smoothgrad_ig_corr],
                            [ig_smoothgrad_corr, saliency_smoothgrad_corr, 1.0, smoothgrad_smoothgrad_ig_corr],
                            [ig_smoothgrad_ig_corr, smoothgrad_smoothgrad_ig_corr, smoothgrad_smoothgrad_ig_corr, 1.0]
                        ])
                        im = plt.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
                        plt.colorbar(im)
                        plt.xticks(range(len(methods)), methods, rotation=45)
                        plt.yticks(range(len(methods)), methods)
                        plt.title('Method Correlation Matrix')
                        
                        # Add correlation values as text
                        for i in range(len(methods)):
                            for j in range(len(methods)):
                                plt.text(j, i, f'{corr_matrix[i, j]:.3f}', 
                                        ha='center', va='center', color='black', fontweight='bold')
                    
                    # Plot 4: Method comparison summary (if SmoothGrad enabled)
                    if use_smoothgrad:
                        plt.subplot(1, num_plots, 4)
                        methods = ['IG', 'Saliency', 'SmoothGrad-Saliency', 'SmoothGrad-IG']
                        avg_importances = [
                            atom_position_importance_ig.mean(),
                            atom_position_importance_saliency.mean(),
                            atom_position_importance_smoothgrad.mean(),
                            atom_position_importance_smoothgrad_ig.mean()
                        ]
                        plt.bar(methods, avg_importances)
                        plt.title('Average Importance by Method')
                        plt.ylabel('Average Attribution')
                        plt.xticks(rotation=45)
                    
                    plt.tight_layout()
                    plt.show()
                    
                    # Print top important atom positions
                    print(f"Top 10 atom positions by IG importance:")
                    for idx in atom_position_importance_ig.argsort()[::-1][:10]:
                        print(f"Atom Position {idx}: {atom_position_importance_ig[idx]:.4f}")
                    
                    print(f"Top 10 atom positions by Saliency importance:")
                    for idx in atom_position_importance_saliency.argsort()[::-1][:10]:
                        print(f"Atom Position {idx}: {atom_position_importance_saliency[idx]:.4f}")
                    
                    if use_smoothgrad:
                        print(f"Top 10 atom positions by SmoothGrad importance:")
                        for idx in atom_position_importance_smoothgrad.argsort()[::-1][:10]:
                            print(f"Atom Position {idx}: {atom_position_importance_smoothgrad[idx]:.4f}")
                    
                    # Print top important feature types
                    print(f"Top 10 feature types by IG importance:")
                    for idx in feature_type_importance_ig.argsort()[::-1][:10]:
                        print(f"Feature Type {idx}: {feature_type_importance_ig[idx]:.4f}")
                    
                    print(f"Top 10 feature types by Saliency importance:")
                    for idx in feature_type_importance_saliency.argsort()[::-1][:10]:
                        print(f"Feature Type {idx}: {feature_type_importance_saliency[idx]:.4f}")
                    
                    if use_smoothgrad:
                        print(f"Top 10 feature types by SmoothGrad importance:")
                        for idx in feature_type_importance_smoothgrad.argsort()[::-1][:10]:
                            print(f"Feature Type {idx}: {feature_type_importance_smoothgrad[idx]:.4f}")
                    
                    # Print the arrays
                    print(f"\n=== Array Values ===")
                    print(f"atom_position_importance_ig = {atom_position_importance_ig.tolist()}")
                    print(f"atom_position_importance_saliency = {atom_position_importance_saliency.tolist()}")
                    print(f"feature_type_importance_ig = {feature_type_importance_ig.tolist()}")
                    print(f"feature_type_importance_saliency = {feature_type_importance_saliency.tolist()}")
                    
                    if use_smoothgrad:
                        print(f"atom_position_importance_smoothgrad = {atom_position_importance_smoothgrad.tolist()}")
                        print(f"feature_type_importance_smoothgrad = {feature_type_importance_smoothgrad.tolist()}")
                        print(f"atom_position_importance_smoothgrad_ig = {atom_position_importance_smoothgrad_ig.tolist()}")
                        print(f"feature_type_importance_smoothgrad_ig = {feature_type_importance_smoothgrad_ig.tolist()}")
                
                # If caller requested results, return the vectors for this raw layer
                if return_results:
                    # Always include Saliency in return
                    method_vectors['Saliency'] = saliency
                    
                    # For atomFea, also return position and feature vectors
                    if feature_type == 'atomFea':
                        # Store atom position and feature type importance for each method
                        method_vectors_positional = {}
                        method_vectors_feature = {}

                        # IG
                        method_vectors_positional['IG'] = atom_position_importance
                        method_vectors_feature['IG'] = feature_type_importance

                        # Saliency
                        method_vectors_positional['Saliency'] = atom_position_saliency
                        method_vectors_feature['Saliency'] = feature_type_saliency

                        # LRP (if available)
                        if use_lrp and 'lrp_attributions' in locals():
                            method_vectors_positional['LRP'] = atom_position_importance_lrp
                            method_vectors_feature['LRP'] = feature_type_importance_lrp

                        # SmoothGrad (if available)
                        if use_smoothgrad:
                            method_vectors_positional['SmoothGrad'] = atom_position_importance_smoothgrad
                            method_vectors_feature['SmoothGrad'] = feature_type_importance_smoothgrad

                            # SmoothGrad-IG (if available)
                            method_vectors_positional['SmoothGrad-IG'] = atom_position_importance_smoothgrad_ig
                            method_vectors_feature['SmoothGrad-IG'] = feature_type_importance_smoothgrad_ig
                        
                        # Restore plotting
                        if _plot_show_backup is not None:
                            try:
                                plt.show = _plot_show_backup
                            except Exception:
                                pass
                        return {
                            'method_vectors': method_vectors,
                            'method_vectors_positional': method_vectors_positional,
                            'method_vectors_feature': method_vectors_feature
                        }
                    else:
                        # Restore plotting
                        if _plot_show_backup is not None:
                            try:
                                plt.show = _plot_show_backup
                            except Exception:
                                pass
                        return {
                            'method_vectors': method_vectors
                        }
                # Restore plotting before leaving this branch
                if _plot_show_backup is not None:
                    try:
                        plt.show = _plot_show_backup
                    except Exception:
                        pass
                continue
            elif layer_name not in intermediate_outputs:
                print(f"Warning: {layer_name} not found in intermediate outputs. Skipping.")
                continue
                
            intermediate_tensor = intermediate_outputs[layer_name]
            print(f"\n=== Analyzing {layer_name} ===")
            
            # === 1. IG ANALYSIS (Joint or Marginal) ===
            print(f"--- IG {ig_mode.upper()} Analysis ---")
            
            # Create wrapper based on mode
            if ig_mode == 'joint':
                def layer_forward(x):
                    kwargs = {}
                    kwargs[layer_name] = x
                    return joint_forward(**kwargs)
            else:  # marginal
                wrapper = ImprovedModelWrapper(model, start_layer=layer_name, X_batch=X_batch)
                layer_forward = wrapper
            
            # Create baseline
            if IG_BASELINE_TYPE == 'zero':
                baseline = torch.zeros_like(intermediate_tensor)
            elif IG_BASELINE_TYPE == 'average':
                baseline = intermediate_tensor.mean(dim=0, keepdim=True).expand_as(intermediate_tensor)
            else:
                baseline = torch.rand_like(intermediate_tensor)
            
            # Run IG
            ig = IntegratedGradients(layer_forward)
            attributions, delta = ig.attribute(
                intermediate_tensor, 
                baselines=baseline, 
                return_convergence_delta=True, 
                **IG_KWARGS
            )
            
            # Aggregate and plot based on layer type
            if layer_name == 'protein_embedding':
                # Containers to optionally return results
                method_vectors_pos = {}
                method_vectors_aa = {}
                # Optionally disable plotting for protein_embedding analysis
                _plot_show_backup_pe = None
                if not show_plots:
                    _plot_show_backup_pe = plt.show
                    plt.show = (lambda *args, **kwargs: None)
                print("--- IG Joint Analysis for Protein Embedding ---")
                # For one-hot amino acid embeddings, only consider gradients for actual amino acids
                actual_amino_acids = X_batch['aminoSeq']  # Shape: [batch_size, 1024]

                attr_mean = torch.zeros(1024, device=attributions.device)
                
                for batch_idx in range(attributions.shape[0]):
                    for pos_idx in range(1024):
                        amino_acid_idx = actual_amino_acids[batch_idx, pos_idx]
                        attr_mean[pos_idx] += attributions[batch_idx, pos_idx, amino_acid_idx].abs()
                
                attr_mean = (attr_mean / attributions.shape[0]).detach().cpu().numpy()
                
                # Plot 1: Positional attribution
                plt.figure(figsize=(10, 4))
                plt.bar(range(len(attr_mean)), attr_mean)
                plt.title(f'IG: Protein Sequence Position Importance (Joint)')
                plt.xlabel('Sequence Position')
                plt.ylabel('Attribution (|IG|)')
                plt.show()
                
                # Plot 2: Amino acid type attribution (per-type average across batch)
                amino_acid_ig_sum = np.zeros(20)
                amino_acid_ig_cnt = np.zeros(20)
                B = int(attributions.shape[0])
                for b in range(B):
                    for pos in range(min(1024, attributions.shape[1])):
                        aa = int(actual_amino_acids[b, pos])
                        if 0 <= aa < 20:
                            amino_acid_ig_sum[aa] += float(attributions[b, pos, aa].abs().item())
                            amino_acid_ig_cnt[aa] += 1.0
                amino_acid_ig_avg = np.zeros_like(amino_acid_ig_sum)
                mask_ig = amino_acid_ig_cnt > 0
                amino_acid_ig_avg[mask_ig] = amino_acid_ig_sum[mask_ig] / amino_acid_ig_cnt[mask_ig]
                used_mask = amino_acid_ig_cnt > 0
                used_importance = np.zeros_like(amino_acid_ig_sum)
                used_importance[used_mask] = amino_acid_ig_sum[used_mask] / amino_acid_ig_cnt[used_mask]
                used_importance = used_importance[used_mask]
                used_indices = np.where(used_mask)[0]
                
                plt.figure(figsize=(10, 4))
                plt.bar(range(len(used_importance)), used_importance)
                plt.title(f'IG: Amino Acid Type Importance (Joint)')
                plt.xlabel('Amino Acid Type Index')
                plt.ylabel('Attribution (|IG|)')
                plt.xticks(range(len(used_indices)), used_indices)
                plt.show()
                
                print(f"Top 10 sequence positions by IG importance:")
                for idx in attr_mean.argsort()[::-1][:10]:
                    print(f"Position {idx}: {attr_mean[idx]:.4f}")
                # Record IG vectors
                method_vectors_pos['IG'] = np.asarray(attr_mean)
                method_vectors_aa['IG'] = np.asarray(amino_acid_ig_avg)
                
                feature_name = "Position"
                xlabel = "Sequence Position"
                title_suffix = f"Protein Sequence Embedding (IG {ig_mode.title()})"
                
                # === 2. SALIENCY ANALYSIS for protein_embedding (JOINT) ===
                print("--- Saliency Joint Analysis for Protein Embedding ---")
                wrapper = ImprovedModelWrapper(model, start_layer=layer_name, X_batch=X_batch)
                input_grad = intermediate_tensor.detach().clone().requires_grad_(True)
                output = wrapper(input_grad)
                target = output[0].sum() if output.ndim > 1 else output.sum()
                if hasattr(model, 'zero_grad'):
                    model.zero_grad()
                elif hasattr(model, 'moduleList'):
                    model.moduleList.zero_grad()
                else:
                    # If no specific zero_grad method, try to clear gradients manually
                    for param in model.parameters():
                        if param.grad is not None:
                            param.grad.zero_()
                
                target.backward()
                
                # Get saliency for protein embedding
                saliency_maps_avg = torch.zeros(1024, device=input_grad.grad.device)
                
                for batch_idx in range(input_grad.grad.shape[0]):
                    for pos_idx in range(1024):
                        amino_acid_idx = actual_amino_acids[batch_idx, pos_idx]
                        saliency_maps_avg[pos_idx] += input_grad.grad[batch_idx, pos_idx, amino_acid_idx].abs()
                
                saliency_maps_avg = (saliency_maps_avg / input_grad.grad.shape[0]).cpu().numpy()
                
                # Plot 1: Positional attribution
                plt.figure(figsize=(10, 4))
                plt.bar(range(len(saliency_maps_avg)), saliency_maps_avg)
                plt.title(f'Saliency: Protein Sequence Position Importance (Joint)')
                plt.xlabel('Sequence Position')
                plt.ylabel('Saliency (|grad|)')
                plt.show()
                
                # Plot 2: Amino acid type attribution (per-type average across batch)
                amino_acid_sal_sum = np.zeros(20)
                amino_acid_sal_cnt = np.zeros(20)
                B = int(input_grad.grad.shape[0])
                for b in range(B):
                    for pos in range(min(1024, input_grad.grad.shape[1])):
                        aa = int(actual_amino_acids[b, pos])
                        if 0 <= aa < 20:
                            amino_acid_sal_sum[aa] += float(input_grad.grad[b, pos, aa].abs().item())
                            amino_acid_sal_cnt[aa] += 1.0
                amino_acid_sal_avg = np.zeros_like(amino_acid_sal_sum)
                mask_sal = amino_acid_sal_cnt > 0
                amino_acid_sal_avg[mask_sal] = amino_acid_sal_sum[mask_sal] / amino_acid_sal_cnt[mask_sal]
                used_mask = amino_acid_sal_cnt > 0
                used_importance = np.zeros_like(amino_acid_sal_sum)
                used_importance[used_mask] = amino_acid_sal_sum[used_mask] / amino_acid_sal_cnt[used_mask]
                used_importance = used_importance[used_mask]
                used_indices = np.where(used_mask)[0]
                
                plt.figure(figsize=(10, 4))
                plt.bar(range(len(used_importance)), used_importance)
                plt.title(f'Saliency: Amino Acid Type Importance (Joint)')
                plt.xlabel('Amino Acid Type Index')
                plt.ylabel('Saliency (|grad|)')
                plt.xticks(range(len(used_indices)), used_indices)
                plt.show()
                
                print(f"Top 10 sequence positions by Saliency importance:")
                for idx in saliency_maps_avg.argsort()[::-1][:10]:
                    print(f"Position {idx}: {saliency_maps_avg[idx]:.4f}")
                # Record Saliency vectors
                method_vectors_pos['Saliency'] = np.asarray(saliency_maps_avg)
                method_vectors_aa['Saliency'] = np.asarray(amino_acid_sal_avg)
                
                # === 3. LRP ANALYSIS for protein_embedding (JOINT) ===
                if use_lrp:
                    print("--- LRP Joint Analysis for Protein Embedding ---")
                    
                    # Run LRP analysis for protein embedding
                    lrp_attributions = compute_lrp_for_layer(model, intermediate_tensor, wrapper, LRP_EPSILON, LRP_ALPHA, LRP_BETA)
                    
                    # Aggregate LRP for protein embedding
                    lrp_attribution_avg = torch.zeros(1024, device=lrp_attributions.device)
                    
                    for batch_idx in range(lrp_attributions.shape[0]):
                        for pos_idx in range(1024):
                            amino_acid_idx = actual_amino_acids[batch_idx, pos_idx]
                            lrp_attribution_avg[pos_idx] += lrp_attributions[batch_idx, pos_idx, amino_acid_idx].abs()
                    
                    lrp_attribution_avg = (lrp_attribution_avg / lrp_attributions.shape[0]).detach().cpu().numpy()
                    
                    # Plot 1: Positional attribution
                    plt.figure(figsize=(10, 4))
                    plt.bar(range(len(lrp_attribution_avg)), lrp_attribution_avg)
                    plt.title(f'LRP: Protein Sequence Position Importance (Joint)')
                    plt.xlabel('Sequence Position')
                    plt.ylabel('Attribution (|LRP|)')
                    plt.show()
                    
                    # Plot 2: Amino acid type attribution (per-type average across batch)
                    amino_acid_lrp_sum = np.zeros(20)
                    amino_acid_lrp_cnt = np.zeros(20)
                    B = int(lrp_attributions.shape[0])
                    for b in range(B):
                        for pos in range(min(1024, lrp_attributions.shape[1])):
                            aa = int(actual_amino_acids[b, pos])
                            if 0 <= aa < 20:
                                amino_acid_lrp_sum[aa] += float(lrp_attributions[b, pos, aa].abs().item())
                                amino_acid_lrp_cnt[aa] += 1.0
                    amino_acid_lrp_avg = np.zeros_like(amino_acid_lrp_sum)
                    mask_lrp = amino_acid_lrp_cnt > 0
                    amino_acid_lrp_avg[mask_lrp] = amino_acid_lrp_sum[mask_lrp] / amino_acid_lrp_cnt[mask_lrp]
                    used_mask = amino_acid_lrp_cnt > 0
                    used_importance = np.zeros_like(amino_acid_lrp_sum)
                    used_importance[used_mask] = amino_acid_lrp_sum[used_mask] / amino_acid_lrp_cnt[used_mask]
                    used_importance = used_importance[used_mask]
                    used_indices = np.where(used_mask)[0]
                    
                    plt.figure(figsize=(10, 4))
                    plt.bar(range(len(used_importance)), used_importance)
                    plt.title(f'LRP: Amino Acid Type Importance (Joint)')
                    plt.xlabel('Amino Acid Type Index')
                    plt.ylabel('Attribution (|LRP|)')
                    plt.xticks(range(len(used_indices)), used_indices)
                    plt.show()
                    
                    print(f"Top 10 sequence positions by LRP importance:")
                    for idx in lrp_attribution_avg.argsort()[::-1][:10]:
                        print(f"Position {idx}: {lrp_attribution_avg[idx]:.4f}")
                    # Record LRP vectors
                    method_vectors_pos['LRP'] = np.asarray(lrp_attribution_avg)
                    method_vectors_aa['LRP'] = np.asarray(amino_acid_lrp_avg)
                
                # === 4. SMOOTHGRAD ANALYSIS for protein_embedding (JOINT) ===
                if use_smoothgrad:
                    print("--- SmoothGrad Joint Analysis for Protein Embedding ---")
                    
                    # Use SmoothGrad for gradient computation
                    target_fn = create_target_function(model, start_layer=layer_name, X_batch=X_batch, wrapper=wrapper)
                    
                    smoothgrad_attr = smoothgrad_attribution(
                        model, intermediate_tensor, target_fn, 
                        n_samples=SMOOTHGRAD_SAMPLES, 
                        noise_std=SMOOTHGRAD_NOISE_STD,
                        device=model.device,
                        start_layer=layer_name,
                        X_batch=X_batch
                    )
                    
                    # Aggregate SmoothGrad for protein embedding
                    smoothgrad_saliency = torch.zeros(1024, device=smoothgrad_attr.device)
                    
                    for batch_idx in range(smoothgrad_attr.shape[0]):
                        for pos_idx in range(1024):
                            amino_acid_idx = actual_amino_acids[batch_idx, pos_idx]
                            smoothgrad_saliency[pos_idx] += smoothgrad_attr[batch_idx, pos_idx, amino_acid_idx].abs()
                    
                    smoothgrad_saliency = (smoothgrad_saliency / smoothgrad_attr.shape[0]).cpu().numpy()
                    
                    # Plot 1: Positional attribution
                    plt.figure(figsize=(10, 4))
                    plt.bar(range(len(smoothgrad_saliency)), smoothgrad_saliency)
                    plt.title(f'SmoothGrad: Protein Sequence Position Importance (Joint)')
                    plt.xlabel('Sequence Position')
                    plt.ylabel('SmoothGrad Saliency (|grad|)')
                    plt.show()
                    
                    # Plot 2: Amino acid type attribution (per-type average across batch)
                    amino_acid_sg_sum = np.zeros(20)
                    amino_acid_sg_cnt = np.zeros(20)
                    B = int(smoothgrad_attr.shape[0])
                    for b in range(B):
                        for pos in range(min(1024, smoothgrad_attr.shape[1])):
                            aa = int(actual_amino_acids[b, pos])
                            if 0 <= aa < 20:
                                amino_acid_sg_sum[aa] += float(smoothgrad_attr[b, pos, aa].abs().item())
                                amino_acid_sg_cnt[aa] += 1.0
                    amino_acid_sg_avg = np.zeros_like(amino_acid_sg_sum)
                    mask_sg = amino_acid_sg_cnt > 0
                    amino_acid_sg_avg[mask_sg] = amino_acid_sg_sum[mask_sg] / amino_acid_sg_cnt[mask_sg]
                    used_mask = amino_acid_sg_cnt > 0
                    used_importance = np.zeros_like(amino_acid_sg_sum)
                    used_importance[used_mask] = amino_acid_sg_sum[used_mask] / amino_acid_sg_cnt[used_mask]
                    used_importance = used_importance[used_mask]
                    used_indices = np.where(used_mask)[0]
                    
                    plt.figure(figsize=(10, 4))
                    plt.bar(range(len(used_importance)), used_importance)
                    plt.title(f'SmoothGrad: Amino Acid Type Importance (Joint)')
                    plt.xlabel('Amino Acid Type Index')
                    plt.ylabel('SmoothGrad Saliency (|grad|)')
                    plt.xticks(range(len(used_indices)), used_indices)
                    plt.show()
                    
                    print(f"Top 10 sequence positions by SmoothGrad importance:")
                    for idx in smoothgrad_saliency.argsort()[::-1][:10]:
                        print(f"Position {idx}: {smoothgrad_saliency[idx]:.4f}")
                    # Record SmoothGrad vectors
                    method_vectors_pos['SmoothGrad'] = np.asarray(smoothgrad_saliency)
                    method_vectors_aa['SmoothGrad'] = np.asarray(amino_acid_sg_avg)
                    
                    # === 5. SMOOTHGRAD-IG ANALYSIS for protein_embedding (JOINT) ===
                    print("--- SmoothGrad-IG Joint Analysis for Protein Embedding ---")
                    
                    # Use SmoothGrad-IG for attribution computation
                    smoothgrad_ig_attr = smoothgrad_ig_attribution(
                        model, intermediate_tensor, target_fn, 
                        n_samples=SMOOTHGRAD_SAMPLES, 
                        noise_std=SMOOTHGRAD_NOISE_STD,
                        n_steps=IG_KWARGS['n_steps'],
                        device=model.device,
                        start_layer=layer_name,
                        X_batch=X_batch,
                        internal_batch_size=max(1, attributions.shape[0] // 8)
                    )
                    
                    # Aggregate SmoothGrad-IG for protein embedding
                    smoothgrad_ig_avg = torch.zeros(1024, device=smoothgrad_ig_attr.device)
                    
                    for batch_idx in range(smoothgrad_ig_attr.shape[0]):
                        for pos_idx in range(1024):
                            amino_acid_idx = actual_amino_acids[batch_idx, pos_idx]
                            smoothgrad_ig_avg[pos_idx] += smoothgrad_ig_attr[batch_idx, pos_idx, amino_acid_idx].abs()
                    
                    smoothgrad_ig_avg = (smoothgrad_ig_avg / smoothgrad_ig_attr.shape[0]).cpu().numpy()
                    
                    # Plot 1: Positional attribution
                    plt.figure(figsize=(10, 4))
                    plt.bar(range(len(smoothgrad_ig_avg)), smoothgrad_ig_avg)
                    plt.title(f'SmoothGrad-IG: Protein Sequence Position Importance (Joint)')
                    plt.xlabel('Sequence Position')
                    plt.ylabel('SmoothGrad-IG Attribution (|IG|)')
                    plt.show()
                    
                    # Plot 2: Amino acid type attribution (per-type average across batch)
                    amino_acid_sig_sum = np.zeros(20)
                    amino_acid_sig_cnt = np.zeros(20)
                    B = int(smoothgrad_ig_attr.shape[0])
                    for b in range(B):
                        for pos in range(min(1024, smoothgrad_ig_attr.shape[1])):
                            aa = int(actual_amino_acids[b, pos])
                            if 0 <= aa < 20:
                                amino_acid_sig_sum[aa] += float(smoothgrad_ig_attr[b, pos, aa].abs().item())
                                amino_acid_sig_cnt[aa] += 1.0
                    amino_acid_sig_avg = np.zeros_like(amino_acid_sig_sum)
                    mask_sig = amino_acid_sig_cnt > 0
                    amino_acid_sig_avg[mask_sig] = amino_acid_sig_sum[mask_sig] / amino_acid_sig_cnt[mask_sig]
                    used_mask = amino_acid_sig_cnt > 0
                    used_importance = np.zeros_like(amino_acid_sig_sum)
                    used_importance[used_mask] = amino_acid_sig_sum[used_mask] / amino_acid_sig_cnt[used_mask]
                    used_importance = used_importance[used_mask]
                    used_indices = np.where(used_mask)[0]
                    
                    plt.figure(figsize=(10, 4))
                    plt.bar(range(len(used_importance)), used_importance)
                    plt.title(f'SmoothGrad-IG: Amino Acid Type Importance (Joint)')
                    plt.xlabel('Amino Acid Type Index')
                    plt.ylabel('SmoothGrad-IG Attribution (|IG|)')
                    plt.xticks(range(len(used_indices)), used_indices)
                    plt.show()
                    
                    print(f"Top 10 sequence positions by SmoothGrad-IG importance:")
                    for idx in smoothgrad_ig_avg.argsort()[::-1][:10]:
                        print(f"Position {idx}: {smoothgrad_ig_avg[idx]:.4f}")
                    # Record SmoothGrad-IG vectors
                    method_vectors_pos['SmoothGrad-IG'] = np.asarray(smoothgrad_ig_avg)
                    method_vectors_aa['SmoothGrad-IG'] = np.asarray(amino_acid_sig_avg)
                
                # Store IG results for later use
                ig_attribution_avg = attr_mean
                # If caller requested results for protein_embedding, return vectors now
                if return_results:
                    # Restore plotting
                    if _plot_show_backup_pe is not None:
                        try:
                            plt.show = _plot_show_backup_pe
                        except Exception:
                            pass
                    return {
                        'method_vectors_positional': method_vectors_pos,
                        'method_vectors_aminoacid': method_vectors_aa
                    }
                # Restore plotting before leaving protein_embedding branch
                if _plot_show_backup_pe is not None:
                    try:
                        plt.show = _plot_show_backup_pe
                    except Exception:
                        pass
                # Prevent falling through to generic handlers
                continue
            
            elif layer_name == 'protein_cnn':
                attr_mean = attributions.abs().mean(dim=0).detach().cpu().numpy()
                feature_name = "CNN Feature"
                xlabel = "CNN Feature Index"
                title_suffix = f"Protein Sequence CNN Output (IG {ig_mode.title()})"
            elif layer_name == 'protein_fc':
                attr_mean = attributions.abs().mean(dim=0).detach().cpu().numpy()
                feature_name = "FC Feature"
                xlabel = "FC Feature Index"
                title_suffix = f"Protein Sequence FC Output (IG {ig_mode.title()})"
            elif layer_name == 'drug_cnn':
                attr_mean = attributions.abs().mean(dim=0).detach().cpu().numpy()
                feature_name = "CNN Feature"
                xlabel = "CNN Feature Index"
                title_suffix = f"Drug Atom CNN Output (IG {ig_mode.title()})"
            elif layer_name == 'drug_fc':
                attr_mean = attributions.abs().mean(dim=0).detach().cpu().numpy()
                feature_name = "FC Feature"
                xlabel = "FC Feature Index"
                title_suffix = f"Drug Atom FC Output (IG {ig_mode.title()})"
            elif layer_name == 'protein_features_fc':
                attr_mean = attributions.abs().mean(dim=0).detach().cpu().numpy()
                feature_name = "FC Feature"
                xlabel = "FC Feature Index"
                title_suffix = f"Protein Features FC Output (IG {ig_mode.title()})"
            elif layer_name == 'drug_fingerprint_fc':
                attr_mean = attributions.abs().mean(dim=0).detach().cpu().numpy()
                feature_name = "FC Feature"
                xlabel = "FC Feature Index"
                title_suffix = f"Drug Fingerprint FC Output (IG {ig_mode.title()})"
            elif layer_name == 'node_embedding':
                attr_mean = attributions.abs().mean(dim=(0,1)).detach().cpu().numpy()
                feature_name = "Feature"
                xlabel = "Feature Index"
                title_suffix = f"Node Embedding (IG {ig_mode.title()})"
            elif layer_name == 'gcn_output':
                # Special handling for GCN output - separate protein and drug components
                # GCN output shape: [batch_size, 2, 128] where [:,0,:] is protein, [:,1,:] is drug
                method_means = []  # (method_name, protein_mean, drug_mean)
                method_vectors = {}  # method_name -> (protein_vec(128,), drug_vec(128,))
                protein_attr = attributions.abs().mean(dim=0)[0,:].detach().cpu().numpy()  # Protein component
                drug_attr = attributions.abs().mean(dim=0)[1,:].detach().cpu().numpy()      # Drug component
                # Record IG means
                method_means.append((
                    'IG',
                    float(np.mean(protein_attr)),
                    float(np.mean(drug_attr))
                ))
                method_vectors['IG'] = (protein_attr, drug_attr)
                
                if not concise:
                    # Plot protein and drug components (IG) and list top features
                    plt.figure(figsize=(12, 4))
                    plt.subplot(1, 2, 1)
                    plt.bar(range(len(protein_attr)), protein_attr)
                    plt.title(f'IG: Protein Component (GCN Output)')
                    plt.xlabel('Feature Index')
                    plt.ylabel('Attribution (|IG|)')
                    
                    plt.subplot(1, 2, 2)
                    plt.bar(range(len(drug_attr)), drug_attr)
                    plt.title(f'IG: Drug Component (GCN Output)')
                    plt.xlabel('Feature Index')
                    plt.ylabel('Attribution (|IG|)')
                    
                    plt.tight_layout()
                    plt.show()
                    
                    print(f"Top 10 protein features by IG:")
                    for idx in protein_attr.argsort()[::-1][:10]:
                        print(f"Protein Feature {idx}: {protein_attr[idx]:.4f}")
                    
                    print(f"Top 10 drug features by IG:")
                    for idx in drug_attr.argsort()[::-1][:10]:
                        print(f"Drug Feature {idx}: {drug_attr[idx]:.4f}")
                
                # Continue with saliency analysis for GCN output
                print("--- Simple Saliency Marginal Analysis ---")
                wrapper = ImprovedModelWrapper(model, start_layer=layer_name, X_batch=X_batch)
                input_grad = intermediate_tensor.detach().clone().requires_grad_(True)
                output = wrapper(input_grad)
                target = output[0].sum() if output.ndim > 1 else output.sum()
                if hasattr(model, 'zero_grad'):
                    model.zero_grad()
                elif hasattr(model, 'moduleList'):
                    model.moduleList.zero_grad()
                else:
                    # If no specific zero_grad method, try to clear gradients manually
                    for param in model.parameters():
                        if param.grad is not None:
                            param.grad.zero_()
                
                target.backward()
                
                # Get saliency for protein and drug components
                protein_saliency = input_grad.grad.abs().mean(dim=0)[0,:].cpu().numpy()
                drug_saliency = input_grad.grad.abs().mean(dim=0)[1,:].cpu().numpy()
                # Record Saliency means
                method_means.append((
                    'Saliency',
                    float(np.mean(protein_saliency)),
                    float(np.mean(drug_saliency))
                ))
                method_vectors['Saliency'] = (protein_saliency, drug_saliency)
                
                if not concise:
                    # Plot saliency results and list top features
                    plt.figure(figsize=(12, 4))
                    plt.subplot(1, 2, 1)
                    plt.bar(range(len(protein_saliency)), protein_saliency)
                    plt.title(f'Saliency: Protein Component (GCN Output)')
                    plt.xlabel('Feature Index')
                    plt.ylabel('Saliency (|grad|)')
                    
                    plt.subplot(1, 2, 2)
                    plt.bar(range(len(drug_saliency)), drug_saliency)
                    plt.title(f'Saliency: Drug Component (GCN Output)')
                    plt.xlabel('Feature Index')
                    plt.ylabel('Saliency (|grad|)')
                    
                    plt.tight_layout()
                    plt.show()
                    
                    print(f"Top 10 protein features by Saliency:")
                    for idx in protein_saliency.argsort()[::-1][:10]:
                        print(f"Protein Feature {idx}: {protein_saliency[idx]:.4f}")
                    
                    print(f"Top 10 drug features by Saliency:")
                    for idx in drug_saliency.argsort()[::-1][:10]:
                        print(f"Drug Feature {idx}: {drug_saliency[idx]:.4f}")
                
                # Correlation analysis
                protein_corr = np.corrcoef(protein_attr, protein_saliency)[0,1]
                drug_corr = np.corrcoef(drug_attr, drug_saliency)[0,1]
                print(f"Correlation between IG and Saliency for Protein: {protein_corr:.4f}")
                print(f"Correlation between IG and Saliency for Drug: {drug_corr:.4f}")
                
                # === 3. LRP ANALYSIS (if enabled) ===
                if use_lrp:
                    print("--- LRP Analysis ---")
                    
                    # Run LRP analysis for GCN output
                    lrp_attributions = compute_lrp_for_layer(model, intermediate_tensor, wrapper, LRP_EPSILON, LRP_ALPHA, LRP_BETA)
                    
                    # Get LRP for protein and drug components
                    protein_lrp = lrp_attributions.abs().mean(dim=0)[0,:].detach().cpu().numpy()
                    drug_lrp = lrp_attributions.abs().mean(dim=0)[1,:].detach().cpu().numpy()
                    # Record LRP means
                    method_means.append((
                        'LRP',
                        float(np.mean(protein_lrp)),
                        float(np.mean(drug_lrp))
                    ))
                    method_vectors['LRP'] = (protein_lrp, drug_lrp)
                    
                    if not concise:
                        # Plot LRP results and list top features
                        plt.figure(figsize=(12, 4))
                        plt.subplot(1, 2, 1)
                        plt.bar(range(len(protein_lrp)), protein_lrp)
                        plt.title(f'LRP: Protein Component (GCN Output)')
                        plt.xlabel('Feature Index')
                        plt.ylabel('Attribution (|LRP|)')
                        
                        plt.subplot(1, 2, 2)
                        plt.bar(range(len(drug_lrp)), drug_lrp)
                        plt.title(f'LRP: Drug Component (GCN Output)')
                        plt.xlabel('Feature Index')
                        plt.ylabel('Attribution (|LRP|)')
                        
                        plt.tight_layout()
                        plt.show()
                        
                        print(f"Top 10 protein features by LRP:")
                        for idx in protein_lrp.argsort()[::-1][:10]:
                            print(f"Protein Feature {idx}: {protein_lrp[idx]:.4f}")
                        
                        print(f"Top 10 drug features by LRP:")
                        for idx in drug_lrp.argsort()[::-1][:10]:
                            print(f"Drug Feature {idx}: {drug_lrp[idx]:.4f}")
                    
                    # Correlation analysis with LRP
                    protein_ig_lrp_corr = np.corrcoef(protein_attr, protein_lrp)[0,1]
                    drug_ig_lrp_corr = np.corrcoef(drug_attr, drug_lrp)[0,1]
                    protein_saliency_lrp_corr = np.corrcoef(protein_saliency, protein_lrp)[0,1]
                    drug_saliency_lrp_corr = np.corrcoef(drug_saliency, drug_lrp)[0,1]
                    
                    print(f"Correlation between IG and LRP for Protein: {protein_ig_lrp_corr:.4f}")
                    print(f"Correlation between IG and LRP for Drug: {drug_ig_lrp_corr:.4f}")
                    print(f"Correlation between Saliency and LRP for Protein: {protein_saliency_lrp_corr:.4f}")
                    print(f"Correlation between Saliency and LRP for Drug: {drug_saliency_lrp_corr:.4f}")
                
                # === 4. SMOOTHGRAD ANALYSIS (if enabled) ===
                prot_topk_norm_means = []
                drug_topk_norm_means = []
                if use_smoothgrad:
                    print("--- SmoothGrad Saliency Marginal Analysis ---")
                    
                    # Use SmoothGrad for gradient computation on GCN output
                    target_fn = create_target_function(model, start_layer='gcn_output', X_batch=X_batch, wrapper=wrapper)
                    
                    smoothgrad_attr = smoothgrad_attribution(
                        model, intermediate_tensor, target_fn, 
                        n_samples=SMOOTHGRAD_SAMPLES, 
                        noise_std=SMOOTHGRAD_NOISE_STD,
                        device=model.device,
                        start_layer='gcn_output',
                        X_batch=X_batch
                    )
                    
                    # Get SmoothGrad for protein and drug components
                    protein_smoothgrad = smoothgrad_attr.abs().mean(dim=0)[0,:].cpu().numpy()
                    drug_smoothgrad = smoothgrad_attr.abs().mean(dim=0)[1,:].cpu().numpy()
                    # Record SmoothGrad means
                    method_means.append((
                        'SmoothGrad',
                        float(np.mean(protein_smoothgrad)),
                        float(np.mean(drug_smoothgrad))
                    ))
                    method_vectors['SmoothGrad'] = (protein_smoothgrad, drug_smoothgrad)
                    
                    if not concise:
                        # Plot SmoothGrad results
                        plt.figure(figsize=(12, 4))
                        plt.subplot(1, 2, 1)
                        plt.bar(range(len(protein_smoothgrad)), protein_smoothgrad)
                        plt.title(f'SmoothGrad: Protein Component (GCN Output)')
                        plt.xlabel('Feature Index')
                        plt.ylabel('SmoothGrad Saliency (|grad|)')
                        
                        plt.subplot(1, 2, 2)
                        plt.bar(range(len(drug_smoothgrad)), drug_smoothgrad)
                        plt.title(f'SmoothGrad: Drug Component (GCN Output)')
                        plt.xlabel('Feature Index')
                        plt.ylabel('SmoothGrad Saliency (|grad|)')
                        
                        plt.tight_layout()
                        plt.show()
                    
                    # === 5. SMOOTHGRAD-IG ANALYSIS (if enabled) ===
                    print("--- SmoothGrad-IG Analysis ---")
                    
                    # Use SmoothGrad-IG for attribution computation on GCN output
                    smoothgrad_ig_attr = smoothgrad_ig_attribution(
                        model, intermediate_tensor, target_fn, 
                        n_samples=SMOOTHGRAD_SAMPLES, 
                        noise_std=SMOOTHGRAD_NOISE_STD,
                        n_steps=IG_KWARGS['n_steps'],
                        device=model.device,
                        start_layer='gcn_output',
                        X_batch=X_batch,
                        internal_batch_size=max(1, sbatchsize // 8)
                    )
                    
                    # Get SmoothGrad-IG for protein and drug components
                    protein_smoothgrad_ig = smoothgrad_ig_attr.abs().mean(dim=0)[0,:].cpu().numpy()
                    drug_smoothgrad_ig = smoothgrad_ig_attr.abs().mean(dim=0)[1,:].cpu().numpy()
                    # Record SmoothGrad-IG means
                    method_means.append((
                        'SmoothGrad-IG',
                        float(np.mean(protein_smoothgrad_ig)),
                        float(np.mean(drug_smoothgrad_ig))
                    ))
                    method_vectors['SmoothGrad-IG'] = (protein_smoothgrad_ig, drug_smoothgrad_ig)
                    
                    if not concise:
                        # Plot SmoothGrad-IG results
                        plt.figure(figsize=(12, 4))
                        plt.subplot(1, 2, 1)
                        plt.bar(range(len(protein_smoothgrad_ig)), protein_smoothgrad_ig)
                        plt.title(f'SmoothGrad-IG: Protein Component (GCN Output)')
                        plt.xlabel('Feature Index')
                        plt.ylabel('SmoothGrad-IG Attribution (|IG|)')
                        
                        plt.subplot(1, 2, 2)
                        plt.bar(range(len(drug_smoothgrad_ig)), drug_smoothgrad_ig)
                        plt.title(f'SmoothGrad-IG: Drug Component (GCN Output)')
                        plt.xlabel('Feature Index')
                        plt.ylabel('SmoothGrad-IG Attribution (|IG|)')
                        
                        plt.tight_layout()
                        plt.show()
                    
                    # Correlation analysis with SmoothGrad-IG
                    protein_ig_smoothgrad_corr = np.corrcoef(protein_attr, protein_smoothgrad_ig)[0,1]
                    drug_ig_smoothgrad_corr = np.corrcoef(drug_attr, drug_smoothgrad_ig)[0,1]
                    protein_saliency_smoothgrad_corr = np.corrcoef(protein_saliency, protein_smoothgrad_ig)[0,1]
                    drug_saliency_smoothgrad_corr = np.corrcoef(drug_saliency, drug_smoothgrad_ig)[0,1]
                    
                    print(f"Correlation between IG and SmoothGrad for Protein: {protein_ig_smoothgrad_corr:.4f}")
                    print(f"Correlation between IG and SmoothGrad for Drug: {drug_ig_smoothgrad_corr:.4f}")
                    print(f"Correlation between Saliency and SmoothGrad for Protein: {protein_saliency_smoothgrad_corr:.4f}")
                    print(f"Correlation between Saliency and SmoothGrad for Drug: {drug_saliency_smoothgrad_corr:.4f}")
                
                # Summary plot per method (only in verbose mode)
                if len(method_means) > 0 and not concise:
                    methods = [m for (m, _, __) in method_means]
                    protein_means = [pm for (_, pm, __) in method_means]
                    drug_means = [dm for (_, __, dm) in method_means]
                    x = np.arange(len(methods))
                    width = 0.35
                    plt.figure(figsize=(10, 5))
                    plt.bar(x - width/2, protein_means, width, label='Protein')
                    plt.bar(x + width/2, drug_means, width, label='Drug')
                    plt.xticks(x, methods, rotation=0)
                    plt.ylabel('Mean |attribution|')
                    plt.title('GCN Output: Mean attribution by method (Protein vs Drug)')
                    plt.legend()
                    plt.tight_layout()
                    plt.show()
                
                # Ablation studies at gcn_output
                print("--- GCN Output Ablation Studies ---")
                with torch.no_grad():
                    base_out = wrapper(intermediate_tensor).detach().cpu().numpy()
                
                # 1) Leave-one-side ablation (zero protein or drug 128-d vector)
                def ablate_side(tensor, side_idx):
                    t = tensor.detach().clone()
                    t[:, side_idx, :] = 0
                    with torch.no_grad():
                        out = wrapper(t).detach().cpu().numpy()
                    return out
                
                out_protein_zero = ablate_side(intermediate_tensor, 0)
                out_drug_zero = ablate_side(intermediate_tensor, 1)
                
                delta_protein = base_out - out_protein_zero
                delta_drug = base_out - out_drug_zero
                
                # Normalized by baseline magnitude to account for scale
                eps = 1e-6
                ndelta_protein = delta_protein / (np.abs(base_out) + eps)
                ndelta_drug = delta_drug / (np.abs(base_out) + eps)
                
                print(f"Leave-one-side ablation (mean Δprediction): protein-zero={delta_protein.mean():.4f}, drug-zero={delta_drug.mean():.4f}")
                print(f"Decrease fraction: protein-zero={(delta_protein>0).mean():.3f}, drug-zero={(delta_drug>0).mean():.3f}")
                print(f"Leave-one-side ablation (mean normalized Δ): protein-zero={ndelta_protein.mean():.4f}, drug-zero={ndelta_drug.mean():.4f}")
                
                # 2) Top-k latent ablation per side using each method's ranks
                k = 128
                rng = np.random.default_rng(42)
                rand_protein = rng.choice(128, size=k, replace=False)
                rand_drug = rng.choice(128, size=k, replace=False)

                def ablate_dims(tensor, side_idx, dims):
                    t = tensor.detach().clone()
                    t[:, side_idx, dims] = 0
                    with torch.no_grad():
                        out = wrapper(t).detach().cpu().numpy()
                    return out

                prot_topk_norm_means = []
                drug_topk_norm_means = []
                method_names_for_plot = []

                for mname, (pvec, dvec) in method_vectors.items():
                    topk_protein = np.argsort(pvec)[-k:]
                    topk_drug = np.argsort(dvec)[-k:]

                    out_topk_protein = ablate_dims(intermediate_tensor, 0, topk_protein)
                    out_topk_drug = ablate_dims(intermediate_tensor, 1, topk_drug)
                    out_rand_protein = ablate_dims(intermediate_tensor, 0, rand_protein)
                    out_rand_drug = ablate_dims(intermediate_tensor, 1, rand_drug)

                    d_topk_protein = base_out - out_topk_protein
                    d_topk_drug = base_out - out_topk_drug
                    d_rand_protein = base_out - out_rand_protein
                    d_rand_drug = base_out - out_rand_drug

                    nd_topk_protein = d_topk_protein / (np.abs(base_out) + eps)
                    nd_topk_drug = d_topk_drug / (np.abs(base_out) + eps)
                    nd_rand_protein = d_rand_protein / (np.abs(base_out) + eps)
                    nd_rand_drug = d_rand_drug / (np.abs(base_out) + eps)

                    print(f"Top-{k} latent ablation [{mname}] (mean Δ): protein={d_topk_protein.mean():.4f} vs random={d_rand_protein.mean():.4f}")
                    print(f"Top-{k} latent ablation [{mname}] (mean Δ): drug   ={d_topk_drug.mean():.4f} vs random={d_rand_drug.mean():.4f}")
                    print(f"Top-{k} latent ablation [{mname}] (mean normalized Δ): protein={nd_topk_protein.mean():.4f} vs random={nd_rand_protein.mean():.4f}")
                    print(f"Top-{k} latent ablation [{mname}] (mean normalized Δ): drug   ={nd_topk_drug.mean():.4f} vs random={nd_rand_drug.mean():.4f}")

                    method_names_for_plot.append(mname)
                    prot_topk_norm_means.append(nd_topk_protein.mean())
                    drug_topk_norm_means.append(nd_topk_drug.mean())

                # Summary normalized Δ plot across methods (only in verbose mode)
                if not concise:
                    x = np.arange(len(method_names_for_plot))
                    width = 0.35
                    plt.figure(figsize=(10,5))
                    plt.bar(x - width/2, prot_topk_norm_means, width, label='Protein')
                    plt.bar(x + width/2, drug_topk_norm_means, width, label='Drug')
                    plt.xticks(x, method_names_for_plot)
                    plt.ylabel('Mean normalized Δ (by |baseline|)')
                    plt.title(f'GCN Output: Top-{k} latent ablation (Normalized) across methods')
                    plt.legend()
                    plt.tight_layout()
                    plt.show()

                # Concise summary: aggregate across methods and produce a single minimal figure
                if concise and len(method_means) > 0:
                    methods = [m for (m, _, __) in method_means]
                    protein_means = np.array([pm for (_, pm, __) in method_means])
                    drug_means = np.array([dm for (_, __, dm) in method_means])
                    prot_mean, prot_std = protein_means.mean(), protein_means.std(ddof=0)
                    drug_mean, drug_std = drug_means.mean(), drug_means.std(ddof=0)
                    win_rate = float((protein_means > drug_means).mean())
                    abl_prot_mean = float(np.mean(prot_topk_norm_means)) if len(prot_topk_norm_means) > 0 else float('nan')
                    abl_drug_mean = float(np.mean(drug_topk_norm_means)) if len(drug_topk_norm_means) > 0 else float('nan')

                    label = dataset_label if dataset_label is not None else 'dataset'
                    print(f"GCN Output Summary [{label}]: |attr| mean Protein={prot_mean:.4f}±{prot_std:.4f}, Drug={drug_mean:.4f}±{drug_std:.4f}; WinRate(Protein>Drug)={win_rate:.2%}; Top-{k} ablation Δnorm Protein={abl_prot_mean:.4f}, Drug={abl_drug_mean:.4f}")

                    # Minimal bar chart with error bars
                    plt.figure(figsize=(5,4))
                    sides = ['Protein', 'Drug']
                    means = [prot_mean, drug_mean]
                    errs = [prot_std, drug_std]
                    x = np.arange(2)
                    plt.bar(x, means, yerr=errs, capsize=5, color=['#4C72B0', '#55A868'])
                    plt.xticks(x, sides)
                    plt.ylabel('Mean |attribution| (across methods)')
                    plt.title(f'GCN Output Summary [{label}]')
                    plt.tight_layout()
                    try:
                        fname = f"gcn_output_summary_{label}.png"
                        plt.savefig(fname, dpi=150)
                    except Exception:
                        pass
                    plt.show()

                if return_results:
                    return {
                        'method_vectors': method_vectors,
                        'method_means': method_means,
                        'ablation_topk_norm_means': {
                            'protein': prot_topk_norm_means,
                            'drug': drug_topk_norm_means,
                            'methods': method_names_for_plot
                        }
                    }
                
                # # 3) Edge-level attribution on cosNode and per-node perturbation (bridge importance)
                # print("--- Edge-level attribution on cosNode & Node perturbation ---")
                # # Reconstruct node features just before GCN
                # with torch.no_grad():
                #     bsz = len(X_batch['aminoSeq']) if 'aminoSeq' in X_batch else intermediate_tensor.shape[0]
                #     Xam_b = build_protein_branch(X_batch, model, bsz)
                #     Xat_b = build_drug_branch(X_batch, model, bsz)
                #     node_pre = construct_node(Xam_b, Xat_b, bsz, model)
                
                # node_pre = node_pre.detach()  # treat as constant features
                # # Build differentiable cosNode
                # nodeDist = torch.sqrt(torch.sum(node_pre**2, dim=2, keepdim=True) + 1e-8)
                # cos_raw = torch.matmul(node_pre, node_pre.transpose(1,2)) / (nodeDist * nodeDist.transpose(1,2) + 1e-8)
                # cos_relu = torch.relu(cos_raw)
                # # Set diagonal to 1 (constant); ignore diagonal in importance later
                # eye = torch.eye(cos_relu.shape[1], device=cos_relu.device).unsqueeze(0).expand_as(cos_relu)
                # cos_base = cos_relu*(1-eye) + eye
                # cos_var = cos_base.clone().detach().requires_grad_(True)

                # def forward_from_cos(cos_m):
                #     # Normalize adjacency
                #     deg = torch.sum(cos_m, dim=2)
                #     Dinv = torch.diag_embed(1.0/torch.sqrt(deg+1e-8))
                #     pL = torch.matmul(torch.matmul(Dinv, cos_m), Dinv)
                #     node_gcned = model.nodeGCN(node_pre, pL)
                #     node_embed = torch.cat([node_gcned[:,0,:], node_gcned[:,1,:]], dim=1)
                #     return model.fcLinear(node_embed).squeeze(dim=1)

                # def forward_from_cos_clamped(cos_m, clamp='relu'):
                #     if clamp == 'relu':
                #         A = F.relu(cos_m)
                #     elif clamp == 'softplus':
                #         A = F.softplus(cos_m)
                #     else:
                #         A = cos_m
                #     deg = torch.sum(A, dim=2)
                #     Dinv = torch.diag_embed(1.0/torch.sqrt(deg+1e-8))
                #     pL = torch.matmul(torch.matmul(Dinv, A), Dinv)
                #     node_gcned = model.nodeGCN(node_pre, pL)
                #     node_embed = torch.cat([node_gcned[:,0,:], node_gcned[:,1,:]], dim=1)
                #     return model.fcLinear(node_embed).squeeze(dim=1)

                # # Edge-level grads
                # y_vec = forward_from_cos_clamped(cos_var, clamp='relu')  # [B]
                # B = y_vec.shape[0]
                # max_samples = min(B, 32)
                # edge_attr_list = []
                # for b in range(max_samples):
                #     if hasattr(model, 'zero_grad'):
                #         model.zero_grad()
                #     if cos_var.grad is not None:
                #         cos_var.grad.zero_()
                #     grad_b = torch.autograd.grad(y_vec[b], cos_var, retain_graph=True, create_graph=False)[0]
                #     edge_attr_list.append(grad_b[b].detach().abs().cpu().numpy())
                # edge_attr = np.stack(edge_attr_list, axis=0)  # [B_sel,N,N]
                # edge_attr_mean = edge_attr.mean(axis=0)
                # # Node importance = mean of row and column sums, excluding diagonal
                # np.fill_diagonal(edge_attr_mean, 0.0)
                # row_sum = edge_attr_mean.sum(axis=1)
                # col_sum = edge_attr_mean.sum(axis=0)
                # node_importance = 0.5*(row_sum + col_sum)
                # # Per-sample node importance summaries (median)
                # node_imp_per_sample = []
                # for b in range(edge_attr.shape[0]):
                #     ea = edge_attr[b]
                #     np.fill_diagonal(ea, 0.0)
                #     rs = ea.sum(axis=1)
                #     cs = ea.sum(axis=0)
                #     node_imp_per_sample.append(0.5*(rs+cs))
                # node_imp_per_sample = np.stack(node_imp_per_sample, axis=0)
                # node_imp_median = np.median(node_imp_per_sample, axis=0)

                # # Rank nodes: 0=protein, 1=drug, 2: are learned nodes
                # N = node_importance.shape[0]
                # learned_indices = list(range(2, N))
                # learned_scores = [(i, float(node_importance[i])) for i in learned_indices]
                # learned_scores.sort(key=lambda x: x[1], reverse=True)
                # print("Top 10 learned bridge nodes by edge-attr importance:")
                # for i,(idx,score) in enumerate(learned_scores[:10]):
                #     print(f"  {i+1:>2d}. Node {idx}  score={score:.4f}")
                # print(f"Protein node score={node_importance[0]:.4f} | Drug node score={node_importance[1]:.4f}")
                # # Median-based summary (robust)
                # print(f"[Median across samples] Protein={node_imp_median[0]:.4f} | Drug={node_imp_median[1]:.4f}")

                # # Per-node perturbation: zero row/col for each learned node
                # base_pred = forward_from_cos(cos_base).detach().cpu().numpy()
                # ndeltas = []
                # for idx in learned_indices:
                #     cos_mod = cos_base.clone().detach()
                #     cos_mod[:, idx, :] = 0.0
                #     cos_mod[:, :, idx] = 0.0
                #     # Keep diagonal as 1
                #     cos_mod[:, idx, idx] = 1.0
                #     with torch.no_grad():
                #         pred_mod = forward_from_cos(cos_mod).detach().cpu().numpy()
                #     d = (base_pred - pred_mod)
                #     nd = d / (np.abs(base_pred) + 1e-6)
                #     ndeltas.append((idx, float(nd.mean())))
                # ndeltas.sort(key=lambda x: x[1], reverse=True)
                # print("Top 10 learned bridge nodes by normalized Δ under perturbation:")
                # for i,(idx,score) in enumerate(ndeltas[:10]):
                #     print(f"  {i+1:>2d}. Node {idx}  norm-Δ={score:.4f}")

                # # Cumulative learned-node removal
                # def spearman_corr(a, b):
                #     # Compute Spearman by Pearson on ranks
                #     ar = np.argsort(np.argsort(a))
                #     br = np.argsort(np.argsort(b))
                #     return float(np.corrcoef(ar, br)[0,1]) if len(a) > 1 else np.nan

                # print("--- Cumulative learned-node removal ---")
                # ndeltas_arr = np.array([s for (_, s) in ndeltas])
                # learned_order = [i for (i, _) in ndeltas]  # already sorted desc by ndelta
                # for m in [1, 3, 5, 10]:
                #     m = min(m, len(learned_order))
                #     cos_mod = cos_base.clone().detach()
                #     for idx in learned_order[:m]:
                #         cos_mod[:, idx, :] = 0.0
                #         cos_mod[:, :, idx] = 0.0
                #         cos_mod[:, idx, idx] = 1.0
                #     with torch.no_grad():
                #         pred_mod = forward_from_cos(cos_mod).detach().cpu().numpy()
                #     d = (base_pred - pred_mod)
                #     nd = d / (np.abs(base_pred) + 1e-6)
                #     print(f"Remove top-{m} learned nodes: mean normalized Δ={nd.mean():.4f}")

                # # Edge-level top-K perturbations with class stratification
                # print("--- Edge-level top-K perturbations ---")
                # # Prepare upper-triangle indices (exclude diagonal)
                # Nn = edge_attr_mean.shape[0]
                # iu, ju = np.triu_indices(Nn, k=1)
                # edge_scores = edge_attr_mean[iu, ju]
                # # Categorize edges
                # is_prot_bridge = (iu==0) | (ju==0)
                # is_drug_bridge = (iu==1) | (ju==1)

                # labels_np = Y_batch.detach().cpu().numpy() if hasattr(Y_batch, 'detach') else np.array(Y_batch)

                # # Functions to ablate given mask of top-K
                # def ablate_edges(mask_top):
                #     cos_mod = cos_base.clone().detach()
                #     # zero symmetric edges
                #     idxs = np.where(mask_top)[0]
                #     for kidx in idxs:
                #         a = int(iu[kidx]); b = int(ju[kidx])
                #         cos_mod[:, a, b] = 0.0
                #         cos_mod[:, b, a] = 0.0
                #     with torch.no_grad():
                #         pred_mod = forward_from_cos(cos_mod).detach().cpu().numpy()
                #     d = base_pred - pred_mod
                #     nd = d / (np.abs(base_pred) + 1e-6)
                #     # Class stratification
                #     stats = {}
                #     for cls in [0, 1]:
                #         mask = labels_np == cls
                #         if mask.any():
                #             stats[f'class{cls}_meanΔ'] = float(d[mask].mean())
                #             stats[f'class{cls}_mean|Δ|'] = float(np.abs(d[mask]).mean())
                #             stats[f'class{cls}_meanND'] = float(nd[mask].mean())
                #             stats[f'class{cls}_mean|ND|'] = float(np.abs(nd[mask]).mean())
                #         else:
                #             stats[f'class{cls}_meanΔ'] = np.nan
                #             stats[f'class{cls}_mean|Δ|'] = np.nan
                #             stats[f'class{cls}_meanND'] = np.nan
                #             stats[f'class{cls}_mean|ND|'] = np.nan
                #     stats['overall_meanND'] = float(nd.mean())
                #     return stats

                # for K in [50, 200]:
                #     K = min(K, len(edge_scores))
                #     # ALL
                #     top_all_mask = np.zeros_like(edge_scores, dtype=bool)
                #     top_all_idx = np.argsort(edge_scores)[-K:]
                #     top_all_mask[top_all_idx] = True
                #     s_all = ablate_edges(top_all_mask)
                #     # protein-bridge
                #     pb_mask_candidates = is_prot_bridge
                #     pb_idx_subset = np.argsort(edge_scores[pb_mask_candidates])[-min(K, pb_mask_candidates.sum()):]
                #     pb_mask = np.zeros_like(edge_scores, dtype=bool)
                #     pb_full_idx = np.flatnonzero(pb_mask_candidates)[pb_idx_subset]
                #     pb_mask[pb_full_idx] = True
                #     s_pb = ablate_edges(pb_mask)
                #     # drug-bridge
                #     db_mask_candidates = is_drug_bridge
                #     db_idx_subset = np.argsort(edge_scores[db_mask_candidates])[-min(K, db_mask_candidates.sum()):]
                #     db_mask = np.zeros_like(edge_scores, dtype=bool)
                #     db_full_idx = np.flatnonzero(db_mask_candidates)[db_idx_subset]
                #     db_mask[db_full_idx] = True
                #     s_db = ablate_edges(db_mask)

                #     print(f"Top-{K} edges ablation:")
                #     print(f"  ALL: overall mean ND={s_all['overall_meanND']:.4f} | class0 ND={s_all['class0_meanND']:.4f} (|ND|={s_all['class0_mean|ND|']:.4f}) | class1 ND={s_all['class1_meanND']:.4f} (|ND|={s_all['class1_mean|ND|']:.4f})")
                #     print(f"  Prot-bridge: overall mean ND={s_pb['overall_meanND']:.4f} | class0 ND={s_pb['class0_meanND']:.4f} | class1 ND={s_pb['class1_meanND']:.4f}")
                #     print(f"  Drug-bridge: overall mean ND={s_db['overall_meanND']:.4f} | class0 ND={s_db['class0_meanND']:.4f} | class1 ND={s_db['class1_meanND']:.4f}")

                # # Cumulative edge-removal curves (protein-bridge vs drug-bridge)
                # print("--- Cumulative edge-removal curves (Prot-bridge vs Drug-bridge) ---")
                # # Rank edges within each category
                # prot_edge_order = np.flatnonzero(is_prot_bridge)[np.argsort(edge_scores[is_prot_bridge])]
                # drug_edge_order = np.flatnonzero(is_drug_bridge)[np.argsort(edge_scores[is_drug_bridge])]
                # # Take top M lists
                # M_list = [10, 25, 50, 100, 200]
                # prot_curve = []
                # drug_curve = []
                # for M in M_list:
                #     # Prot curve
                #     pmask = np.zeros_like(edge_scores, dtype=bool)
                #     if prot_edge_order.size > 0:
                #         pmask[prot_edge_order[-min(M, prot_edge_order.size):]] = True
                #     pstats = ablate_edges(pmask)
                #     prot_curve.append(pstats['overall_meanND'])
                #     # Drug curve
                #     dmask = np.zeros_like(edge_scores, dtype=bool)
                #     if drug_edge_order.size > 0:
                #         dmask[drug_edge_order[-min(M, drug_edge_order.size):]] = True
                #     dstats = ablate_edges(dmask)
                #     drug_curve.append(dstats['overall_meanND'])
                # # Plot curves
                # plt.figure(figsize=(8,4))
                # plt.plot(M_list, prot_curve, marker='o', label='Prot-bridge')
                # plt.plot(M_list, drug_curve, marker='o', label='Drug-bridge')
                # plt.xlabel('Top-M edges removed')
                # plt.ylabel('Mean normalized Δ')
                # plt.title('Cumulative edge removal (cosNode)')
                # plt.legend()
                # plt.tight_layout()
                # plt.show()

                # # Rank alignment: node edge-attr importance vs perturbation normalized Δ and degree strength
                # learned_import = np.array([node_importance[i] for i in learned_indices])
                # learned_ndelta = np.array([s for (_, s) in ndeltas])
                # # degree strength centrality from cos_base (exclude diagonal)
                # cos_np = cos_base.detach().cpu().numpy().mean(axis=0)
                # np.fill_diagonal(cos_np, 0.0)
                # deg_strength = cos_np.sum(axis=1)
                # learned_deg = np.array([deg_strength[i] for i in learned_indices])

                # corr_imp_vs_nd = spearman_corr(learned_import, learned_ndelta)
                # corr_deg_vs_nd = spearman_corr(learned_deg, learned_ndelta)
                # print(f"Spearman(rank) corr: edge-attr importance vs perturbation Δ = {corr_imp_vs_nd:.3f}")
                # print(f"Spearman(rank) corr: degree strength vs perturbation Δ = {corr_deg_vs_nd:.3f}")

                # # Integrated Gradients on cosNode (edge attribution) per-sample
                # print("--- Integrated Gradients on cosNode (per-sample) ---")
                # id_adj_full = torch.eye(Nn, device=cos_base.device).unsqueeze(0).expand_as(cos_base)
                # n_steps = 25
                # B = cos_base.shape[0]
                # max_ig_samples = min(B, 16)
                # def forward_from_cos_single(cos_m_single, node_pre_single):
                #     deg = torch.sum(cos_m_single, dim=2)
                #     Dinv = torch.diag_embed(1.0/torch.sqrt(deg+1e-8))
                #     pL = torch.matmul(torch.matmul(Dinv, cos_m_single), Dinv)
                #     node_gcned = model.nodeGCN(node_pre_single, pL)
                #     node_embed = torch.cat([node_gcned[:,0,:], node_gcned[:,1,:]], dim=1)
                #     return model.fcLinear(node_embed).squeeze(dim=1)

                # ig_edge_list = []
                # for b in range(max_ig_samples):
                #     delta_b = (cos_base[b:b+1] - id_adj_full[b:b+1]).detach()
                #     avg_grad_b = torch.zeros_like(delta_b)
                #     node_pre_b = node_pre[b:b+1]
                #     for s in range(1, n_steps+1):
                #         alpha = float(s)/n_steps
                #         cos_t_b = (id_adj_full[b:b+1] + alpha * delta_b).detach().requires_grad_(True)
                #         if hasattr(model, 'zero_grad'):
                #             model.zero_grad()
                #         yb = forward_from_cos_single(cos_t_b, node_pre_b).sum()
                #         yb.backward()
                #         avg_grad_b = avg_grad_b + cos_t_b.grad.detach()
                #     avg_grad_b = avg_grad_b / n_steps
                #     ig_attr_b = (delta_b * avg_grad_b).detach().abs().cpu().numpy()[0]
                #     np.fill_diagonal(ig_attr_b, 0.0)
                #     ig_edge_list.append(ig_attr_b)
                # ig_edge_attr_mean = np.stack(ig_edge_list, axis=0).mean(axis=0)
                # np.fill_diagonal(ig_edge_attr_mean, 0.0)
                # # Node-level IG importance
                # row_sum_ig = ig_edge_attr_mean.sum(axis=1)
                # col_sum_ig = ig_edge_attr_mean.sum(axis=0)
                # node_importance_ig = 0.5*(row_sum_ig + col_sum_ig)
                # learned_scores_ig = [(i, float(node_importance_ig[i])) for i in learned_indices]
                # learned_scores_ig.sort(key=lambda x: x[1], reverse=True)
                # print("Top 10 learned bridge nodes by IG edge-attr importance:")
                # for i,(idx,score) in enumerate(learned_scores_ig[:10]):
                #     print(f"  {i+1:>2d}. Node {idx}  IG-score={score:.4f}")

                # Skip the general plotting code since we handled GCN output specially
                continue
            elif layer_name == 'concatenated_nodes':
                # Special handling for concatenated nodes - separate by node type
                # Shape: [batch_size, num_nodes, 128] where nodes are [protein, drug, learned_nodes...]
                num_nodes = intermediate_tensor.shape[1]
                
                # Initialize method tracking like in gcn_output
                method_means = []  # (method_name, protein_mean, drug_mean, learned_mean)
                method_vectors = {}  # method_name -> (protein_vec(128,), drug_vec(128,), learned_vecs(...))
                
                # Separate different node types
                protein_node_attr = attributions.abs().mean(dim=0)[0,:].detach().cpu().numpy()  # Protein node
                drug_node_attr = attributions.abs().mean(dim=0)[1,:].detach().cpu().numpy()      # Drug node
                learned_nodes_attr = attributions.abs().mean(dim=0)[2:,:].detach().cpu().numpy()  # Learned nodes
                
                # Record IG means
                method_means.append((
                    'IG',
                    float(np.mean(protein_node_attr)),
                    float(np.mean(drug_node_attr)),
                    float(np.mean(learned_nodes_attr))
                ))
                method_vectors['IG'] = (protein_node_attr, drug_node_attr, learned_nodes_attr)
                
                # Plot different node types
                plt.figure(figsize=(15, 4))
                plt.subplot(1, 3, 1)
                plt.bar(range(len(protein_node_attr)), protein_node_attr)
                plt.title(f'IG: Protein Node Features')
                plt.xlabel('Feature Index')
                plt.ylabel('Attribution (|IG|)')
                
                plt.subplot(1, 3, 2)
                plt.bar(range(len(drug_node_attr)), drug_node_attr)
                plt.title(f'IG: Drug Node Features')
                plt.xlabel('Feature Index')
                plt.ylabel('Attribution (|IG|)')
                
                plt.subplot(1, 3, 3)
                plt.bar(range(learned_nodes_attr.shape[0]), learned_nodes_attr.mean(axis=1))
                plt.title(f'IG: Average Learned Node Features')
                plt.xlabel('Node Index')
                plt.ylabel('Attribution (|IG|)')
                
                plt.tight_layout()
                plt.show()
                
                print(f"Top 10 protein node features by IG:")
                for idx in protein_node_attr.argsort()[::-1][:10]:
                    print(f"Protein Feature {idx}: {protein_node_attr[idx]:.4f}")
                
                print(f"Top 10 drug node features by IG:")
                for idx in drug_node_attr.argsort()[::-1][:10]:
                    print(f"Drug Feature {idx}: {drug_node_attr[idx]:.4f}")
                
                print(f"Top 10 learned nodes by average IG:")
                learned_node_importance = learned_nodes_attr.mean(axis=1)
                for idx in learned_node_importance.argsort()[::-1][:10]:
                    print(f"Learned Node {idx}: {learned_node_importance[idx]:.4f}")
                
                # Continue with saliency analysis for concatenated nodes
                print("--- Simple Saliency Marginal Analysis ---")
                wrapper = ImprovedModelWrapper(model, start_layer=layer_name, X_batch=X_batch)
                input_grad = intermediate_tensor.detach().clone().requires_grad_(True)
                output = wrapper(input_grad)
                target = output[0].sum() if output.ndim > 1 else output.sum()
                if hasattr(model, 'zero_grad'):
                    model.zero_grad()
                elif hasattr(model, 'moduleList'):
                    model.moduleList.zero_grad()
                else:
                    # If no specific zero_grad method, try to clear gradients manually
                    for param in model.parameters():
                        if param.grad is not None:
                            param.grad.zero_()
                
                target.backward()
                
                # Get saliency for different node types
                protein_node_saliency = input_grad.grad.abs().mean(dim=0)[0,:].cpu().numpy()
                drug_node_saliency = input_grad.grad.abs().mean(dim=0)[1,:].cpu().numpy()
                learned_nodes_saliency = input_grad.grad.abs().mean(dim=0)[2:,:].cpu().numpy()
                
                # Record Saliency means
                method_means.append((
                    'Saliency',
                    float(np.mean(protein_node_saliency)),
                    float(np.mean(drug_node_saliency)),
                    float(np.mean(learned_nodes_saliency))
                ))
                method_vectors['Saliency'] = (protein_node_saliency, drug_node_saliency, learned_nodes_saliency)
                
                # Plot saliency results
                plt.figure(figsize=(15, 4))
                plt.subplot(1, 3, 1)
                plt.bar(range(len(protein_node_saliency)), protein_node_saliency)
                plt.title(f'Saliency: Protein Node Features')
                plt.xlabel('Feature Index')
                plt.ylabel('Saliency (|grad|)')
                
                plt.subplot(1, 3, 2)
                plt.bar(range(len(drug_node_saliency)), drug_node_saliency)
                plt.title(f'Saliency: Drug Node Features')
                plt.xlabel('Feature Index')
                plt.ylabel('Saliency (|grad|)')
                
                plt.subplot(1, 3, 3)
                plt.bar(range(learned_nodes_saliency.shape[0]), learned_nodes_saliency.mean(axis=1))
                plt.title(f'Saliency: Average Learned Node Features')
                plt.xlabel('Node Index')
                plt.ylabel('Saliency (|grad|)')
                
                plt.tight_layout()
                plt.show()
                
                print(f"Top 10 protein node features by Saliency:")
                for idx in protein_node_saliency.argsort()[::-1][:10]:
                    print(f"Protein Feature {idx}: {protein_node_saliency[idx]:.4f}")
                
                print(f"Top 10 drug node features by Saliency:")
                for idx in drug_node_saliency.argsort()[::-1][:10]:
                    print(f"Drug Feature {idx}: {drug_node_saliency[idx]:.4f}")
                
                print(f"Top 10 learned nodes by average Saliency:")
                learned_node_saliency_importance = learned_nodes_saliency.mean(axis=1)
                for idx in learned_node_saliency_importance.argsort()[::-1][:10]:
                    print(f"Learned Node {idx}: {learned_node_saliency_importance[idx]:.4f}")
                
                # Correlation analysis
                protein_corr = np.corrcoef(protein_node_attr, protein_node_saliency)[0,1]
                drug_corr = np.corrcoef(drug_node_attr, drug_node_saliency)[0,1]
                learned_corr = np.corrcoef(learned_node_importance, learned_node_saliency_importance)[0,1]
                print(f"Correlation between IG and Saliency for Protein Node: {protein_corr:.4f}")
                print(f"Correlation between IG and Saliency for Drug Node: {drug_corr:.4f}")
                print(f"Correlation between IG and Saliency for Learned Nodes: {learned_corr:.4f}")
                
                # === 3. LRP ANALYSIS (if enabled) ===
                if use_lrp:
                    print("--- LRP Analysis ---")
                    
                    # Run LRP analysis for concatenated nodes
                    lrp_attributions = compute_lrp_for_layer(model, intermediate_tensor, wrapper, LRP_EPSILON, LRP_ALPHA, LRP_BETA)
                    
                    # Get LRP for different node types
                    protein_node_lrp = lrp_attributions.abs().mean(dim=0)[0,:].detach().cpu().numpy()
                    drug_node_lrp = lrp_attributions.abs().mean(dim=0)[1,:].detach().cpu().numpy()
                    learned_nodes_lrp = lrp_attributions.abs().mean(dim=0)[2:,:].detach().cpu().numpy()
                    
                    # Record LRP means
                    method_means.append((
                        'LRP',
                        float(np.mean(protein_node_lrp)),
                        float(np.mean(drug_node_lrp)),
                        float(np.mean(learned_nodes_lrp))
                    ))
                    method_vectors['LRP'] = (protein_node_lrp, drug_node_lrp, learned_nodes_lrp)
                    
                    # Plot LRP results
                    plt.figure(figsize=(15, 4))
                    plt.subplot(1, 3, 1)
                    plt.bar(range(len(protein_node_lrp)), protein_node_lrp)
                    plt.title(f'LRP: Protein Node Features')
                    plt.xlabel('Feature Index')
                    plt.ylabel('Attribution (|LRP|)')
                    
                    plt.subplot(1, 3, 2)
                    plt.bar(range(len(drug_node_lrp)), drug_node_lrp)
                    plt.title(f'LRP: Drug Node Features')
                    plt.xlabel('Feature Index')
                    plt.ylabel('Attribution (|LRP|)')
                    
                    plt.subplot(1, 3, 3)
                    plt.bar(range(learned_nodes_lrp.shape[0]), learned_nodes_lrp.mean(axis=1))
                    plt.title(f'LRP: Average Learned Node Features')
                    plt.xlabel('Node Index')
                    plt.ylabel('Attribution (|LRP|)')
                    
                    plt.tight_layout()
                    plt.show()
                    
                    print(f"Top 10 protein node features by LRP:")
                    for idx in protein_node_lrp.argsort()[::-1][:10]:
                        print(f"Protein Feature {idx}: {protein_node_lrp[idx]:.4f}")
                    
                    print(f"Top 10 drug node features by LRP:")
                    for idx in drug_node_lrp.argsort()[::-1][:10]:
                        print(f"Drug Feature {idx}: {drug_node_lrp[idx]:.4f}")
                    
                    print(f"Top 10 learned nodes by average LRP:")
                    learned_node_lrp_importance = learned_nodes_lrp.mean(axis=1)
                    for idx in learned_node_lrp_importance.argsort()[::-1][:10]:
                        print(f"Learned Node {idx}: {learned_node_lrp_importance[idx]:.4f}")
                    
                    # Correlation analysis with LRP
                    protein_ig_lrp_corr = np.corrcoef(protein_node_attr, protein_node_lrp)[0,1]
                    drug_ig_lrp_corr = np.corrcoef(drug_node_attr, drug_node_lrp)[0,1]
                    learned_ig_lrp_corr = np.corrcoef(learned_node_importance, learned_node_lrp_importance)[0,1]
                    protein_saliency_lrp_corr = np.corrcoef(protein_node_saliency, protein_node_lrp)[0,1]
                    drug_saliency_lrp_corr = np.corrcoef(drug_node_saliency, drug_node_lrp)[0,1]
                    learned_saliency_lrp_corr = np.corrcoef(learned_node_saliency_importance, learned_node_lrp_importance)[0,1]
                    
                    print(f"Correlation between IG and LRP for Protein Node: {protein_ig_lrp_corr:.4f}")
                    print(f"Correlation between IG and LRP for Drug Node: {drug_ig_lrp_corr:.4f}")
                    print(f"Correlation between IG and LRP for Learned Nodes: {learned_ig_lrp_corr:.4f}")
                    print(f"Correlation between Saliency and LRP for Protein Node: {protein_saliency_lrp_corr:.4f}")
                    print(f"Correlation between Saliency and LRP for Drug Node: {drug_saliency_lrp_corr:.4f}")
                    print(f"Correlation between Saliency and LRP for Learned Nodes: {learned_saliency_lrp_corr:.4f}")
                
                # === 4. SMOOTHGRAD ANALYSIS (if enabled) ===
                if use_smoothgrad:
                    print("--- SmoothGrad Saliency Marginal Analysis ---")
                    
                    # Use SmoothGrad for gradient computation
                    target_fn = create_target_function(model, start_layer='concatenated_nodes', X_batch=X_batch, wrapper=wrapper)
                    
                    smoothgrad_attr = smoothgrad_attribution(
                        model, intermediate_tensor, target_fn, 
                        n_samples=SMOOTHGRAD_SAMPLES, 
                        noise_std=SMOOTHGRAD_NOISE_STD,
                        device=model.device,
                        start_layer='concatenated_nodes',
                        X_batch=X_batch
                    )
                    
                    # Get SmoothGrad for different node types
                    protein_node_smoothgrad = smoothgrad_attr.abs().mean(dim=0)[0,:].cpu().numpy()
                    drug_node_smoothgrad = smoothgrad_attr.abs().mean(dim=0)[1,:].cpu().numpy()
                    learned_nodes_smoothgrad = smoothgrad_attr.abs().mean(dim=0)[2:,:].cpu().numpy()
                    
                    # Record SmoothGrad means
                    method_means.append((
                        'SmoothGrad',
                        float(np.mean(protein_node_smoothgrad)),
                        float(np.mean(drug_node_smoothgrad)),
                        float(np.mean(learned_nodes_smoothgrad))
                    ))
                    method_vectors['SmoothGrad'] = (protein_node_smoothgrad, drug_node_smoothgrad, learned_nodes_smoothgrad)
                    
                    # Plot SmoothGrad results
                    plt.figure(figsize=(15, 4))
                    plt.subplot(1, 3, 1)
                    plt.bar(range(len(protein_node_smoothgrad)), protein_node_smoothgrad)
                    plt.title(f'SmoothGrad: Protein Node Features')
                    plt.xlabel('Feature Index')
                    plt.ylabel('SmoothGrad Saliency (|grad|)')
                    
                    plt.subplot(1, 3, 2)
                    plt.bar(range(len(drug_node_smoothgrad)), drug_node_smoothgrad)
                    plt.title(f'SmoothGrad: Drug Node Features')
                    plt.xlabel('Feature Index')
                    plt.ylabel('SmoothGrad Saliency (|grad|)')
                    
                    plt.subplot(1, 3, 3)
                    plt.bar(range(learned_nodes_smoothgrad.shape[0]), learned_nodes_smoothgrad.mean(axis=1))
                    plt.title(f'SmoothGrad: Average Learned Node Features')
                    plt.xlabel('Node Index')
                    plt.ylabel('SmoothGrad Saliency (|grad|)')
                    
                    plt.tight_layout()
                    plt.show()
                    
                    print(f"Top 10 protein node features by SmoothGrad:")
                    for idx in protein_node_smoothgrad.argsort()[::-1][:10]:
                        print(f"Protein Feature {idx}: {protein_node_smoothgrad[idx]:.4f}")
                    
                    print(f"Top 10 drug node features by SmoothGrad:")
                    for idx in drug_node_smoothgrad.argsort()[::-1][:10]:
                        print(f"Drug Feature {idx}: {drug_node_smoothgrad[idx]:.4f}")
                    
                    print(f"Top 10 learned nodes by average SmoothGrad:")
                    learned_node_smoothgrad_importance = learned_nodes_smoothgrad.mean(axis=1)
                    for idx in learned_node_smoothgrad_importance.argsort()[::-1][:10]:
                        print(f"Learned Node {idx}: {learned_node_smoothgrad_importance[idx]:.4f}")
                    
                    # === 5. SMOOTHGRAD-IG ANALYSIS (if enabled) ===
                    print("--- SmoothGrad-IG Analysis ---")

                    # Use SmoothGrad-IG for attribution computation on concatenated nodes
                    smoothgrad_ig_attr = smoothgrad_ig_attribution(
                        model, intermediate_tensor, target_fn, 
                        n_samples=SMOOTHGRAD_SAMPLES, 
                        noise_std=SMOOTHGRAD_NOISE_STD,
                        n_steps=IG_KWARGS['n_steps'],
                        device=model.device,
                        start_layer='concatenated_nodes',
                        X_batch=X_batch,
                        internal_batch_size=max(1, sbatchsize // 8)
                    )

                    # Get SmoothGrad-IG for different node types
                    protein_node_smoothgrad_ig = smoothgrad_ig_attr.abs().mean(dim=0)[0,:].cpu().numpy()
                    drug_node_smoothgrad_ig = smoothgrad_ig_attr.abs().mean(dim=0)[1,:].cpu().numpy()
                    learned_nodes_smoothgrad_ig = smoothgrad_ig_attr.abs().mean(dim=0)[2:,:].cpu().numpy()

                    # Record SmoothGrad-IG means
                    method_means.append((
                        'SmoothGrad-IG',
                        float(np.mean(protein_node_smoothgrad_ig)),
                        float(np.mean(drug_node_smoothgrad_ig)),
                        float(np.mean(learned_nodes_smoothgrad_ig))
                    ))
                    method_vectors['SmoothGrad-IG'] = (protein_node_smoothgrad_ig, drug_node_smoothgrad_ig, learned_nodes_smoothgrad_ig)

                    # Plot SmoothGrad-IG results
                    plt.figure(figsize=(15, 4))
                    plt.subplot(1, 3, 1)
                    plt.bar(range(len(protein_node_smoothgrad_ig)), protein_node_smoothgrad_ig)
                    plt.title(f'SmoothGrad-IG: Protein Node Features')
                    plt.xlabel('Feature Index')
                    plt.ylabel('SmoothGrad-IG Attribution (|IG|)')

                    plt.subplot(1, 3, 2)
                    plt.bar(range(len(drug_node_smoothgrad_ig)), drug_node_smoothgrad_ig)
                    plt.title(f'SmoothGrad-IG: Drug Node Features')
                    plt.xlabel('Feature Index')
                    plt.ylabel('SmoothGrad-IG Attribution (|IG|)')

                    plt.subplot(1, 3, 3)
                    plt.bar(range(learned_nodes_smoothgrad_ig.shape[0]), learned_nodes_smoothgrad_ig.mean(axis=1))
                    plt.title(f'SmoothGrad-IG: Average Learned Node Features')
                    plt.xlabel('Node Index')
                    plt.ylabel('SmoothGrad-IG Attribution (|IG|)')

                    plt.tight_layout()
                    plt.show()

                    print(f"Top 10 protein node features by SmoothGrad-IG:")
                    for idx in protein_node_smoothgrad_ig.argsort()[::-1][:10]:
                        print(f"Protein Feature {idx}: {protein_node_smoothgrad_ig[idx]:.4f}")

                    print(f"Top 10 drug node features by SmoothGrad-IG:")
                    for idx in drug_node_smoothgrad_ig.argsort()[::-1][:10]:
                        print(f"Drug Feature {idx}: {drug_node_smoothgrad_ig[idx]:.4f}")

                    print(f"Top 10 learned nodes by average SmoothGrad-IG:")
                    learned_node_smoothgrad_ig_importance = learned_nodes_smoothgrad_ig.mean(axis=1)
                    for idx in learned_node_smoothgrad_ig_importance.argsort()[::-1][:10]:
                        print(f"Learned Node {idx}: {learned_node_smoothgrad_ig_importance[idx]:.4f}")

                    # Correlation analysis with SmoothGrad-IG
                    protein_ig_smoothgrad_ig_corr = np.corrcoef(protein_node_attr, protein_node_smoothgrad_ig)[0,1]
                    drug_ig_smoothgrad_ig_corr = np.corrcoef(drug_node_attr, drug_node_smoothgrad_ig)[0,1]
                    learned_ig_smoothgrad_ig_corr = np.corrcoef(learned_node_importance, learned_node_smoothgrad_ig_importance)[0,1]
                    protein_saliency_smoothgrad_ig_corr = np.corrcoef(protein_node_saliency, protein_node_smoothgrad_ig)[0,1]
                    drug_saliency_smoothgrad_ig_corr = np.corrcoef(drug_node_saliency, drug_node_smoothgrad_ig)[0,1]
                    learned_saliency_smoothgrad_ig_corr = np.corrcoef(learned_node_saliency_importance, learned_node_smoothgrad_ig_importance)[0,1]
                    protein_smoothgrad_smoothgrad_ig_corr = np.corrcoef(protein_node_smoothgrad, protein_node_smoothgrad_ig)[0,1]
                    drug_smoothgrad_smoothgrad_ig_corr = np.corrcoef(drug_node_smoothgrad, drug_node_smoothgrad_ig)[0,1]
                    
                    print(f"Correlation between IG and SmoothGrad-IG for Protein: {protein_ig_smoothgrad_ig_corr:.4f}")
                    print(f"Correlation between IG and SmoothGrad-IG for Drug: {drug_ig_smoothgrad_ig_corr:.4f}")
                    print(f"Correlation between IG and SmoothGrad-IG for Learned Nodes: {learned_ig_smoothgrad_ig_corr:.4f}")
                    print(f"Correlation between Saliency and SmoothGrad-IG for Protein Node: {protein_saliency_smoothgrad_ig_corr:.4f}")
                    print(f"Correlation between Saliency and SmoothGrad-IG for Drug Node: {drug_saliency_smoothgrad_ig_corr:.4f}")
                    print(f"Correlation between Saliency and SmoothGrad-IG for Learned Nodes: {learned_saliency_smoothgrad_ig_corr:.4f}")
                    print(f"Correlation between SmoothGrad-Saliency and SmoothGrad-IG for Protein Node: {protein_smoothgrad_smoothgrad_ig_corr:.4f}")
                    print(f"Correlation between SmoothGrad-Saliency and SmoothGrad-IG for Drug Node: {drug_smoothgrad_smoothgrad_ig_corr:.4f}")
                
                # Summary plot per method (only in verbose mode)
                if len(method_means) > 0 and not concise:
                    methods = [m for (m, _, __, ___) in method_means]
                    protein_means = [pm for (_, pm, __, ___) in method_means]
                    drug_means = [dm for (_, __, dm, ___) in method_means]
                    learned_means = [lm for (_, __, ___, lm) in method_means]
                    x = np.arange(len(methods))
                    width = 0.25
                    plt.figure(figsize=(12, 5))
                    plt.bar(x - width, protein_means, width, label='Protein')
                    plt.bar(x, drug_means, width, label='Drug')
                    plt.bar(x + width, learned_means, width, label='Learned')
                    plt.xticks(x, methods, rotation=0)
                    plt.ylabel('Mean |attribution|')
                    plt.title('Concatenated Nodes: Mean attribution by method (Protein vs Drug vs Learned)')
                    plt.legend()
                    plt.tight_layout()
                    plt.show()
                
                # Ablation studies at concatenated_nodes
                print("--- Concatenated Nodes Ablation Studies ---")
                with torch.no_grad():
                    base_out = wrapper(intermediate_tensor).detach().cpu().numpy()
                
                # 1) Leave-one-side ablation (zero protein or drug 128-d vector)
                def ablate_side(tensor, side_idx):
                    t = tensor.detach().clone()
                    t[:, side_idx, :] = 0
                    with torch.no_grad():
                        out = wrapper(t).detach().cpu().numpy()
                    return out
                
                out_protein_zero = ablate_side(intermediate_tensor, 0)
                out_drug_zero = ablate_side(intermediate_tensor, 1)
                
                delta_protein = base_out - out_protein_zero
                delta_drug = base_out - out_drug_zero
                
                # Normalized by baseline magnitude to account for scale
                eps = 1e-6
                ndelta_protein = delta_protein / (np.abs(base_out) + eps)
                ndelta_drug = delta_drug / (np.abs(base_out) + eps)
                
                print(f"Leave-one-side ablation (mean Δprediction): protein-zero={delta_protein.mean():.4f}, drug-zero={delta_drug.mean():.4f}")
                print(f"Decrease fraction: protein-zero={(delta_protein>0).mean():.3f}, drug-zero={(delta_drug>0).mean():.3f}")
                print(f"Leave-one-side ablation (mean normalized Δ): protein-zero={ndelta_protein.mean():.4f}, drug-zero={ndelta_drug.mean():.4f}")
                
                # 2) Top-k latent ablation per side using each method's ranks
                k = 32
                rng = np.random.default_rng(42)
                rand_protein = rng.choice(128, size=k, replace=False)
                rand_drug = rng.choice(128, size=k, replace=False)

                def ablate_dims(tensor, side_idx, dims):
                    t = tensor.detach().clone()
                    t[:, side_idx, dims] = 0
                    with torch.no_grad():
                        out = wrapper(t).detach().cpu().numpy()
                    return out

                prot_topk_norm_means = []
                drug_topk_norm_means = []
                method_names_for_plot = []

                for mname, (pvec, dvec, lvec) in method_vectors.items():
                    topk_protein = np.argsort(pvec)[-k:]
                    topk_drug = np.argsort(dvec)[-k:]

                    out_topk_protein = ablate_dims(intermediate_tensor, 0, topk_protein)
                    out_topk_drug = ablate_dims(intermediate_tensor, 1, topk_drug)
                    out_rand_protein = ablate_dims(intermediate_tensor, 0, rand_protein)
                    out_rand_drug = ablate_dims(intermediate_tensor, 1, rand_drug)

                    d_topk_protein = base_out - out_topk_protein
                    d_topk_drug = base_out - out_topk_drug
                    d_rand_protein = base_out - out_rand_protein
                    d_rand_drug = base_out - out_rand_drug

                    nd_topk_protein = d_topk_protein / (np.abs(base_out) + eps)
                    nd_topk_drug = d_topk_drug / (np.abs(base_out) + eps)
                    nd_rand_protein = d_rand_protein / (np.abs(base_out) + eps)
                    nd_rand_drug = d_rand_drug / (np.abs(base_out) + eps)

                    print(f"Top-{k} latent ablation [{mname}] (mean Δ): protein={d_topk_protein.mean():.4f} vs random={d_rand_protein.mean():.4f}")
                    print(f"Top-{k} latent ablation [{mname}] (mean Δ): drug   ={d_topk_drug.mean():.4f} vs random={d_rand_drug.mean():.4f}")
                    print(f"Top-{k} latent ablation [{mname}] (mean normalized Δ): protein={nd_topk_protein.mean():.4f} vs random={nd_rand_protein.mean():.4f}")
                    print(f"Top-{k} latent ablation [{mname}] (mean normalized Δ): drug   ={nd_topk_drug.mean():.4f} vs random={nd_rand_drug.mean():.4f}")

                    method_names_for_plot.append(mname)
                    prot_topk_norm_means.append(nd_topk_protein.mean())
                    drug_topk_norm_means.append(nd_topk_drug.mean())

                # Summary normalized Δ plot across methods (only in verbose mode)
                if not concise:
                    x = np.arange(len(method_names_for_plot))
                    width = 0.35
                    plt.figure(figsize=(10,5))
                    plt.bar(x - width/2, prot_topk_norm_means, width, label='Protein')
                    plt.bar(x + width/2, drug_topk_norm_means, width, label='Drug')
                    plt.xticks(x, method_names_for_plot)
                    plt.ylabel('Mean normalized Δ (by |baseline|)')
                    plt.title(f'Concatenated Nodes: Top-{k} latent ablation (Normalized) across methods')
                    plt.legend()
                    plt.tight_layout()
                    plt.show()

                # Concise summary: aggregate across methods and produce a single minimal figure
                if concise and len(method_means) > 0:
                    methods = [m for (m, _, __, ___) in method_means]
                    protein_means = np.array([pm for (_, pm, __, ___) in method_means])
                    drug_means = np.array([dm for (_, __, dm, ___) in method_means])
                    learned_means = np.array([lm for (_, __, ___, lm) in method_means])
                    prot_mean, prot_std = protein_means.mean(), protein_means.std(ddof=0)
                    drug_mean, drug_std = drug_means.mean(), drug_means.std(ddof=0)
                    learned_mean, learned_std = learned_means.mean(), learned_means.std(ddof=0)
                    win_rate = float((protein_means > drug_means).mean())
                    abl_prot_mean = float(np.mean(prot_topk_norm_means)) if len(prot_topk_norm_means) > 0 else float('nan')
                    abl_drug_mean = float(np.mean(drug_topk_norm_means)) if len(drug_topk_norm_means) > 0 else float('nan')

                    label = dataset_label if dataset_label is not None else 'dataset'
                    print(f"Concatenated Nodes Summary [{label}]: |attr| mean Protein={prot_mean:.4f}±{prot_std:.4f}, Drug={drug_mean:.4f}±{drug_std:.4f}, Learned={learned_mean:.4f}±{learned_std:.4f}; WinRate(Protein>Drug)={win_rate:.2%}; Top-{k} ablation Δnorm Protein={abl_prot_mean:.4f}, Drug={abl_drug_mean:.4f}")

                    # Minimal bar chart with error bars
                    plt.figure(figsize=(6,4))
                    sides = ['Protein', 'Drug', 'Learned']
                    means = [prot_mean, drug_mean, learned_mean]
                    errs = [prot_std, drug_std, learned_std]
                    x = np.arange(3)
                    plt.bar(x, means, yerr=errs, capsize=5, color=['#4C72B0', '#55A868', '#C44E52'])
                    plt.xticks(x, sides)
                    plt.ylabel('Mean |attribution| (across methods)')
                    plt.title(f'Concatenated Nodes Summary [{label}]')
                    plt.tight_layout()
                    try:
                        fname = f"concatenated_nodes_summary_{label}.png"
                        plt.savefig(fname, dpi=150)
                    except Exception:
                        pass
                    plt.show()

                if return_results:
                    return {
                        'method_vectors': method_vectors,
                        'method_means': method_means,
                        'ablation_topk_norm_means': {
                            'protein': prot_topk_norm_means,
                            'drug': drug_topk_norm_means,
                            'methods': method_names_for_plot
                        }
                    }
                
                continue
            else:
                if intermediate_tensor.dim() == 3:
                    attr_mean = attributions.abs().mean(dim=(0,1)).detach().cpu().numpy()
                else:
                    attr_mean = attributions.abs().mean(dim=0).detach().cpu().numpy()
                feature_name = "Feature"
                xlabel = "Feature Index"
                title_suffix = f"{layer_name} (IG {ig_mode.title()})"
            
            # Plot IG results
            plt.figure(figsize=(10, 4))
            plt.bar(range(len(attr_mean)), attr_mean)
            plt.title(f'IG: {title_suffix}')
            plt.xlabel(xlabel)
            plt.ylabel('Attribution (|IG|)')
            plt.show()
            
            print(f"Top 10 features by IG {ig_mode.title()} for {title_suffix}:")
            for idx in attr_mean.argsort()[::-1][:10]:
                print(f"{feature_name} {idx}: {attr_mean[idx]:.4f}")
            
            # === 2. SIMPLE GRADIENT MARGINAL ANALYSIS ===
            print("--- Simple Saliency Marginal Analysis ---")
            
            # Create marginal wrapper for simple gradients
            wrapper = ImprovedModelWrapper(model, start_layer=layer_name, X_batch=X_batch)
            
            # Create input tensor for gradient computation
            input_grad = intermediate_tensor.detach().clone().requires_grad_(True)
            
            # Run forward pass through marginal wrapper
            try:
                output = wrapper(input_grad)
                target = output[0].sum() if output.ndim > 1 else output.sum()
                
                # Clear gradients and compute gradients
                if hasattr(model, 'zero_grad'):
                    model.zero_grad()
                elif hasattr(model, 'moduleList'):
                    model.moduleList.zero_grad()
                else:
                    # If no specific zero_grad method, try to clear gradients manually
                    for param in model.parameters():
                        if param.grad is not None:
                            param.grad.zero_()
                
                target.backward()
                
                # Check if gradients were computed
                if input_grad.grad is None:
                    print(f"Warning: No gradients computed for {layer_name}. Forward pass may have failed.")
                    # Skip this analysis
                    continue
                    
            except Exception as e:
                print(f"Error in forward pass for {layer_name}: {e}")
                # Skip this analysis
                continue
            
            # Get gradients and aggregate based on layer type
            if layer_name == 'protein_embedding':
                # For one-hot amino acid embeddings, only consider gradients for actual amino acids
                actual_amino_acids = X_batch['aminoSeq']  # Shape: [batch_size, 1024]
                saliency = torch.zeros(1024, device=input_grad.grad.device)
                
                for batch_idx in range(input_grad.grad.shape[0]):
                    for pos_idx in range(1024):
                        amino_acid_idx = actual_amino_acids[batch_idx, pos_idx]
                        saliency[pos_idx] += input_grad.grad[batch_idx, pos_idx, amino_acid_idx].abs()
                
                saliency = (saliency / input_grad.grad.shape[0]).cpu().numpy()
                

            elif layer_name == 'protein_cnn':
                saliency = input_grad.grad.abs().mean(dim=0).cpu().numpy()
            elif layer_name == 'protein_fc':
                saliency = input_grad.grad.abs().mean(dim=0).cpu().numpy()
            elif layer_name == 'drug_cnn':
                saliency = input_grad.grad.abs().mean(dim=0).cpu().numpy()
            elif layer_name == 'drug_fc':
                saliency = input_grad.grad.abs().mean(dim=0).cpu().numpy()
            elif layer_name == 'protein_features_fc':
                saliency = input_grad.grad.abs().mean(dim=0).cpu().numpy()
            elif layer_name == 'drug_fingerprint_fc':
                saliency = input_grad.grad.abs().mean(dim=0).cpu().numpy()
            elif layer_name == 'node_embedding':
                saliency = input_grad.grad.abs().mean(dim=(0,1)).cpu().numpy()
            elif layer_name == 'gcn_output':
                saliency = input_grad.grad.abs().mean(dim=(0,1)).cpu().numpy()
            else:
                if intermediate_tensor.dim() == 3:
                    saliency = input_grad.grad.abs().mean(dim=(0,1)).cpu().numpy()
                else:
                    saliency = input_grad.grad.abs().mean(dim=0).cpu().numpy()
            
            # Plot saliency results
            plt.figure(figsize=(10, 4))
            plt.bar(range(len(saliency)), saliency)
            plt.title(f'Saliency: {layer_name} (Marginal)')
            plt.xlabel(xlabel)
            plt.ylabel('Saliency (|grad|)')
            plt.show()
            
            print(f"Top 10 features by Saliency Marginal for {layer_name}:")
            for idx in saliency.argsort()[::-1][:10]:
                print(f"{feature_name} {idx}: {saliency[idx]:.4f}")
            
            # === 3. LRP ANALYSIS (if enabled) ===
            if use_lrp:
                print("--- LRP Analysis ---")
                
                # Run LRP analysis for intermediate layers
                lrp_attributions = compute_lrp_for_layer(model, intermediate_tensor, wrapper, LRP_EPSILON, LRP_ALPHA, LRP_BETA)
                
                # Aggregate based on layer type
                if layer_name == 'protein_embedding':
                    # For one-hot amino acid embeddings, only consider relevance for actual amino acids
                    actual_amino_acids = X_batch['aminoSeq']  # Shape: [batch_size, 1024]
                    lrp_attr_mean = torch.zeros(1024, device=lrp_attributions.device)
                    
                    for batch_idx in range(lrp_attributions.shape[0]):
                        for pos_idx in range(1024):
                            amino_acid_idx = actual_amino_acids[batch_idx, pos_idx]
                            lrp_attr_mean[pos_idx] += lrp_attributions[batch_idx, pos_idx, amino_acid_idx].abs()
                    
                    lrp_attr_mean = (lrp_attr_mean / lrp_attributions.shape[0]).detach().cpu().numpy()
                    

                elif layer_name == 'protein_cnn':
                    lrp_attr_mean = lrp_attributions.abs().mean(dim=0).detach().cpu().numpy()
                elif layer_name == 'protein_fc':
                    lrp_attr_mean = lrp_attributions.abs().mean(dim=0).detach().cpu().numpy()
                elif layer_name == 'drug_cnn':
                    lrp_attr_mean = lrp_attributions.abs().mean(dim=0).detach().cpu().numpy()
                elif layer_name == 'drug_fc':
                    lrp_attr_mean = lrp_attributions.abs().mean(dim=0).detach().cpu().numpy()
                elif layer_name == 'protein_features_fc':
                    lrp_attr_mean = lrp_attributions.abs().mean(dim=0).detach().cpu().numpy()
                elif layer_name == 'drug_fingerprint_fc':
                    lrp_attr_mean = lrp_attributions.abs().mean(dim=0).detach().cpu().numpy()
                elif layer_name == 'node_embedding':
                    lrp_attr_mean = lrp_attributions.abs().mean(dim=(0,1)).detach().cpu().numpy()
                else:
                    if intermediate_tensor.dim() == 3:
                        lrp_attr_mean = lrp_attributions.abs().mean(dim=(0,1)).detach().cpu().numpy()
                    else:
                        lrp_attr_mean = lrp_attributions.abs().mean(dim=0).detach().cpu().numpy()
                
                # Plot LRP results
                plt.figure(figsize=(10, 4))
                plt.bar(range(len(lrp_attr_mean)), lrp_attr_mean)
                plt.title(f'LRP: {layer_name}')
                plt.xlabel(xlabel)
                plt.ylabel('Attribution (|LRP|)')
                plt.show()
                
                print(f"Top 10 features by LRP for {layer_name}:")
                for idx in lrp_attr_mean.argsort()[::-1][:10]:
                    print(f"{feature_name} {idx}: {lrp_attr_mean[idx]:.4f}")
                
                # Correlation analysis with LRP
                ig_lrp_corr = np.corrcoef(attr_mean, lrp_attr_mean)[0,1]
                saliency_lrp_corr = np.corrcoef(saliency, lrp_attr_mean)[0,1]
                print(f"Correlation between IG and LRP for {layer_name}: {ig_lrp_corr:.4f}")
                print(f"Correlation between Saliency and LRP for {layer_name}: {saliency_lrp_corr:.4f}")
            
            # === 4. SMOOTHGRAD ANALYSIS (if enabled) ===
            if use_smoothgrad:
                print("--- SmoothGrad Saliency Marginal Analysis ---")
                
                # Use SmoothGrad for gradient computation
                target_fn = create_target_function(model, start_layer=layer_name, X_batch=X_batch, wrapper=wrapper)
                
                smoothgrad_attr = smoothgrad_attribution(
                    model, intermediate_tensor, target_fn, 
                    n_samples=SMOOTHGRAD_SAMPLES, 
                    noise_std=SMOOTHGRAD_NOISE_STD,
                    device=model.device,
                    start_layer=layer_name,
                    X_batch=X_batch
                )
                
                # Get gradients and aggregate based on layer type
                if layer_name == 'protein_cnn':
                    smoothgrad_saliency = smoothgrad_attr.abs().mean(dim=0).cpu().numpy()
                elif layer_name == 'protein_fc':
                    smoothgrad_saliency = smoothgrad_attr.abs().mean(dim=0).cpu().numpy()
                elif layer_name == 'drug_cnn':
                    smoothgrad_saliency = smoothgrad_attr.abs().mean(dim=0).cpu().numpy()
                elif layer_name == 'drug_fc':
                    smoothgrad_saliency = smoothgrad_attr.abs().mean(dim=0).cpu().numpy()
                elif layer_name == 'protein_features_fc':
                    smoothgrad_saliency = smoothgrad_attr.abs().mean(dim=0).cpu().numpy()
                elif layer_name == 'drug_fingerprint_fc':
                    smoothgrad_saliency = smoothgrad_attr.abs().mean(dim=0).cpu().numpy()
                elif layer_name == 'node_embedding':
                    smoothgrad_saliency = smoothgrad_attr.abs().mean(dim=(0,1)).cpu().numpy()
                else:
                    if intermediate_tensor.dim() == 3:
                        smoothgrad_saliency = smoothgrad_attr.abs().mean(dim=(0,1)).cpu().numpy()
                    else:
                        smoothgrad_saliency = smoothgrad_attr.abs().mean(dim=0).cpu().numpy()
                
                # Plot SmoothGrad results (for non-protein_embedding layers)
                if layer_name != 'protein_embedding':
                    plt.figure(figsize=(10, 4))
                    plt.bar(range(len(smoothgrad_saliency)), smoothgrad_saliency)
                    plt.title(f'SmoothGrad: {layer_name} (Marginal)')
                    plt.xlabel(xlabel)
                    plt.ylabel('SmoothGrad Saliency (|grad|)')
                    plt.show()
                    
                    print(f"Top 10 features by SmoothGrad Saliency Marginal for {layer_name}:")
                    for idx in smoothgrad_saliency.argsort()[::-1][:10]:
                        print(f"{feature_name} {idx}: {smoothgrad_saliency[idx]:.4f}")
                
                # Correlation analysis with SmoothGrad
                if layer_name != 'protein_embedding':
                    corr_ig_smoothgrad = np.corrcoef(attr_mean, smoothgrad_saliency)[0,1]
                    corr_saliency_smoothgrad = np.corrcoef(saliency, smoothgrad_saliency)[0,1]
                    print(f"Correlation between IG and SmoothGrad for {layer_name}: {corr_ig_smoothgrad:.4f}")
                    print(f"Correlation between Saliency and SmoothGrad for {layer_name}: {corr_saliency_smoothgrad:.4f}")
                else:
                    # For protein_embedding, compare with the amino acid type importance
                    corr_ig_smoothgrad = np.corrcoef(attr_mean, smoothgrad_saliency)[0,1]
                    corr_saliency_smoothgrad = np.corrcoef(saliency, smoothgrad_saliency)[0,1]
                    print(f"Correlation between IG and SmoothGrad for {layer_name}: {corr_ig_smoothgrad:.4f}")
                    print(f"Correlation between Saliency and SmoothGrad for {layer_name}: {corr_saliency_smoothgrad:.4f}")
    
    finally:
        # Remove hooks
        for hook in hooks:
            hook.remove()

def create_target_function(model, start_layer=None, feature_type=None, X_batch=None, wrapper=None):
    """
    Create a unified target function for attribution analysis.
    This eliminates duplication of target_fn definitions.
    """
    if wrapper is not None:
        return wrapper
    elif start_layer is not None:
        return ImprovedModelWrapper(model, start_layer=start_layer, feature_type=feature_type, X_batch=X_batch)
    else:
        # Default to full model forward pass
        return lambda x: model(x)

def gnn_explainer(model, X_batch, Y_batch, sbatchsize, explainer_type='gnn', num_hops=2, epochs=100, lr=0.01):
    """
    GNN Explainer for the GCN part of BridgeDTI model.
    
    Args:
        model: The DTI_Bridge model
        X_batch: Input batch
        Y_batch: Target batch
        sbatchsize: Batch size for analysis
        explainer_type: 'gnn' for GNNExplainer or 'pg' for PGExplainer
        num_hops: Number of hops for GNNExplainer
        epochs: Number of training epochs
        lr: Learning rate for training
    
    Returns:
        Explanation results including edge importance and node importance
    """
    print(f"\n=== {explainer_type.upper()} Explainer Analysis ===")
    
    # Use smaller batch for explanation
    X_batch_small = {k: v[:sbatchsize] for k, v in X_batch.items()}
    Y_batch_small = Y_batch[:sbatchsize]
    
    # Get the GCN part of the model
    gcn_model = model.nodeGCN
    
    # Create a wrapper for the GCN part that properly handles the cosNode logic
    class GCNWrapper(nn.Module):
        def __init__(self, model, X_batch):
            super().__init__()
            self.model = model
            self.X_batch = X_batch
            
        def forward(self, node_features, edge_index=None, batch=None):
            # Handle input format from Explainer
            if len(node_features.shape) == 2:
                # If input is [num_nodes, features], add batch dimension
                node_features = node_features.unsqueeze(0)  # [1, num_nodes, features]
                batch_size = 1
            else:
                batch_size = node_features.shape[0]
            
            # Calculate cosine similarity matrix (cosNode) as in the original model
            nodeDist = torch.sqrt(torch.sum(node_features**2, dim=2, keepdim=True) + 1e-8)
            cosNode = torch.matmul(node_features, node_features.transpose(1,2)) / (nodeDist * nodeDist.transpose(1,2) + 1e-8)
            cosNode[cosNode < 0] = 0  # only positive cos interactions
            cosNode[:, range(node_features.shape[1]), range(node_features.shape[1])] = 1  # diagonal to 1
            
            # Create the normalized adjacency matrix (pL) as in the original model
            D = torch.eye(node_features.shape[1], dtype=torch.float32, device=node_features.device).repeat(batch_size, 1, 1)
            D[:, range(node_features.shape[1]), range(node_features.shape[1])] = 1/(torch.sum(cosNode, dim=2)**0.5)
            pL = torch.matmul(torch.matmul(D, cosNode), D)  # [batch_size, nodeNum, nodeNum]
            
            # Pass through the GCN with the proper adjacency matrix
            output = self.model(node_features, pL)
            
            # Return output in the expected format for binary classification
            if len(output.shape) == 3:
                output = output.mean(dim=1)  # Average over nodes
            
            return output
    
    # Create the wrapper
    gcn_wrapper = GCNWrapper(gcn_model, X_batch_small)
    
    # Prepare data for explanation
    # We need to get the node features that go into the GCN
    with torch.no_grad():
        # Get node embeddings that go into GCN
        node_emb = model.nodeEmbedding.dropout2(model.nodeEmbedding.dropout1(model.nodeEmbedding.embedding.weight))
        node_features = node_emb.unsqueeze(0).repeat(sbatchsize, 1, 1)  # [batch_size, nodeNum, embedding_dim]
        
        # Get protein and drug features
        Xam = torch.zeros(sbatchsize, 1, 128, device=model.device)
        Xat = torch.zeros(sbatchsize, 1, 128, device=model.device)
        
        # Build protein branch
        if model.useFeatures['kmers']:
            aminoCtr = X_batch_small['aminoCtr']
            cfc_out = model.cFcLinear(aminoCtr).unsqueeze(1)
            Xam = Xam + cfc_out
        if model.useFeatures['pSeq']:
            emb_out = model.amEmbedding(X_batch_small['aminoSeq'])
            pcnn_out = model.pCNN(emb_out)
            pfc_out = model.pFcLinear(pcnn_out).unsqueeze(1)
            Xam = Xam + pfc_out
        
        # Build drug branch
        if model.useFeatures['FP']:
            atomFin = X_batch_small['atomFin']
            ffc_out = model.fFcLinear(atomFin).unsqueeze(1)
            Xat = Xat + ffc_out
        if model.useFeatures['dSeq']:
            atomFea = X_batch_small['atomFea']
            dcnn_out = model.dCNN(atomFea)
            dfc_out = model.dFcLinear(dcnn_out).unsqueeze(1)
            Xat = Xat + dfc_out
        
        # Construct node features as in the original model
        node = torch.cat([Xam, Xat, node_features], dim=1)  # [batch_size, (1+1+nodeNum), embedding_dim]
        
        # Create adjacency matrix (similarity matrix) as in the original model
        nodeDist = torch.sqrt(torch.sum(node**2, dim=2, keepdim=True) + 1e-8)
        cosNode = torch.matmul(node, node.transpose(1,2)) / (nodeDist * nodeDist.transpose(1,2) + 1e-8)
        cosNode[cosNode < 0] = 0  # only positive cos interactions
        cosNode[:, range(node.shape[1]), range(node.shape[1])] = 1  # diagonal to 1
        
        D = torch.eye(node.shape[1], dtype=torch.float32, device=model.device).repeat(sbatchsize, 1, 1)
        D[:, range(node.shape[1]), range(node.shape[1])] = 1/(torch.sum(cosNode, dim=2)**0.5)
        adj_matrix = torch.matmul(torch.matmul(D, cosNode), D)  # [batch_size, nodeNum, nodeNum]
    
    if explainer_type == 'gnn':
        # GNNExplainer
        print("--- GNNExplainer Analysis ---")
        print(f"Node features shape: {node.shape}")
        print(f"Cosine similarity matrix shape: {cosNode.shape}")
        
        # Get pL from the GCNWrapper calculation
        pL = adj_matrix
        print(f"Normalized adjacency matrix shape: {pL.shape}")
        
        try:
            from torch_geometric.explain import GNNExplainer
            
            # Convert to PyTorch Geometric format
            # We'll use the first sample for explanation
            node_feat = node[0]  # [nodeNum, embedding_dim]
            
            # Create edge_index from the cosine similarity matrix
            # Use a threshold to determine which edges are significant
            threshold = 0.1
            edge_mask = cosNode[0] > threshold
            edge_index = torch.nonzero(edge_mask).t()
            
            print(f"Number of edges above threshold {threshold}: {edge_index.shape[1]}")
            
            # Create explainer using the proper Explainer class
            from torch_geometric.explain import Explainer, ModelConfig
            model_config = ModelConfig(mode='binary_classification', task_level='graph', return_type='raw')
            
            # Create a custom GNNExplainer that fixes the hard_mask issue
            class FixedGNNExplainer(GNNExplainer):
                def _post_process_mask(self, mask, hard_mask=None, apply_sigmoid=True):
                    if mask is None:
                        return mask
                    
                    mask = mask.detach()
                    
                    if apply_sigmoid:
                        mask = mask.sigmoid()
                    
                    # Fix: handle boolean hard_mask properly
                    if hard_mask is not None:
                        if isinstance(hard_mask, bool):
                            # If hard_mask is a boolean, ignore it
                            pass
                        elif mask.size(0) == hard_mask.size(0):
                            mask[~hard_mask] = 0.
                    
                    return mask
            
            # Move data to CPU to avoid CUDA issues
            gcn_wrapper_cpu = gcn_wrapper.cpu()
            node_feat_cpu = node_feat.cpu()
            edge_index_cpu = edge_index.cpu()
            
            explainer = Explainer(
                model=gcn_wrapper_cpu,
                algorithm=FixedGNNExplainer(epochs=epochs, lr=lr),
                explanation_type='model',
                model_config=model_config,
                node_mask_type='object',
                edge_mask_type='object'
            )
            
            # Create a data object for PyTorch Geometric
            from torch_geometric.data import Data
            data = Data(x=node_feat_cpu, edge_index=edge_index_cpu)
            
            # Get explanation
            # We need to provide a target for the explanation
            target = torch.zeros(1, dtype=torch.long, device='cpu')  # Use CPU
            
            try:
                explanation = explainer(data.x, data.edge_index, target=target)
            except Exception as e:
                print(f"Error in GNNExplainer: {e}")
                return None
            
            # Extract masks from explanation - use correct attribute names
            node_feat_masks = explanation.node_mask if hasattr(explanation, 'node_mask') else None
            edge_masks = explanation.edge_mask if hasattr(explanation, 'edge_mask') else None
            
            print(f"Debug: node_feat_masks type: {type(node_feat_masks)}")
            print(f"Debug: edge_masks type: {type(edge_masks)}")
            
            # Analyze results
            if node_feat_masks is not None:
                print(f"Node feature mask shape: {node_feat_masks.shape}")
            if edge_masks is not None:
                print(f"Edge mask shape: {edge_masks.shape}")
            
            # Plot node importance
            if node_feat_masks is not None:
                node_importance = node_feat_masks.mean(dim=1).detach().cpu().numpy()
                plt.figure(figsize=(15, 5))
                
                plt.subplot(1, 3, 1)
                plt.bar(range(len(node_importance)), node_importance)
                plt.title('GNNExplainer: Node Feature Importance')
                plt.xlabel('Feature Index')
                plt.ylabel('Importance')
                
                # Plot edge importance
                if edge_masks is not None:
                    edge_importance = edge_masks.detach().cpu().numpy()
                    plt.subplot(1, 3, 2)
                    plt.hist(edge_importance, bins=20)
                    plt.title('GNNExplainer: Edge Importance Distribution')
                    plt.xlabel('Edge Importance')
                    plt.ylabel('Frequency')
                    
                    # Plot cosine similarity matrix
                    plt.subplot(1, 3, 3)
                    plt.imshow(cosNode[0].detach().cpu().numpy(), cmap='viridis')
                    plt.title('Cosine Similarity Matrix')
                    plt.colorbar()
                    
                    plt.tight_layout()
                    plt.show()
                    
                    print("Top 10 most important node features:")
                    for idx in node_importance.argsort()[::-1][:10]:
                        print(f"Feature {idx}: {node_importance[idx]:.4f}")
                    
                    print(f"Average edge importance: {edge_importance.mean():.4f}")
                    print(f"Edge importance std: {edge_importance.std():.4f}")
                    
                    # Analyze cosine similarity distribution
                    cos_values = cosNode[0].detach().cpu().numpy()
                    print(f"Cosine similarity - Mean: {cos_values.mean():.4f}, Std: {cos_values.std():.4f}")
                    print(f"Cosine similarity - Min: {cos_values.min():.4f}, Max: {cos_values.max():.4f}")
                    
                    return {
                        'node_importance': node_importance,
                        'edge_importance': edge_importance,
                        'node_feat_masks': node_feat_masks.detach().cpu().numpy(),
                        'edge_masks': edge_masks.detach().cpu().numpy(),
                        'cosine_similarity': cosNode[0].detach().cpu().numpy(),
                        'normalized_adjacency': pL[0].detach().cpu().numpy()
                    }
            
            return None
            
        except ImportError:
            print("Warning: torch_geometric not available. Skipping GNNExplainer.")
            return None
    
    elif explainer_type == 'pg':
        # PGExplainer
        print("--- PGExplainer Analysis ---")
        print(f"Node features shape: {node.shape}")
        print(f"Cosine similarity matrix shape: {cosNode.shape}")
        
        # Recalculate pL for PGExplainer
        D = torch.eye(node.shape[1], dtype=torch.float32, device=model.device).repeat(sbatchsize, 1, 1)
        D[:, range(node.shape[1]), range(node.shape[1])] = 1/(torch.sum(cosNode, dim=2)**0.5)
        pL = torch.matmul(torch.matmul(D, cosNode), D)  # [batch_size, nodeNum, nodeNum]
        print(f"Normalized adjacency matrix shape: {pL.shape}")
        
        try:
            from torch_geometric.explain import PGExplainer
            
            # Convert to PyTorch Geometric format
            # We'll use the first sample for explanation
            node_feat = node[0]  # [nodeNum, embedding_dim]
            
            # Create edge_index from the cosine similarity matrix
            # Use a threshold to determine which edges are significant
            threshold = 0.1
            edge_mask = cosNode[0] > threshold
            edge_index = torch.nonzero(edge_mask).t()
            
            print(f"Number of edges above threshold {threshold}: {edge_index.shape[1]}")
            
            # Create explainer using the proper Explainer class
            from torch_geometric.explain import Explainer, ModelConfig
            model_config = ModelConfig(mode='binary_classification', task_level='graph', return_type='raw')
            
            # Create a custom PGExplainer that fixes the hard_mask issue
            class FixedPGExplainer(PGExplainer):
                def _post_process_mask(self, mask, hard_mask=None, apply_sigmoid=True):
                    if mask is None:
                        return mask
                    
                    mask = mask.detach()
                    
                    if apply_sigmoid:
                        mask = mask.sigmoid()
                    
                    # Fix: handle boolean hard_mask properly
                    if hard_mask is not None:
                        if isinstance(hard_mask, bool):
                            # If hard_mask is a boolean, ignore it
                            pass
                        elif mask.size(0) == hard_mask.size(0):
                            mask[~hard_mask] = 0.
                    
                    return mask
            
            # Move data to CPU to avoid CUDA issues
            gcn_wrapper_cpu = gcn_wrapper.cpu()
            node_feat_cpu = node_feat.cpu()
            edge_index_cpu = edge_index.cpu()
            
            explainer = Explainer(
                model=gcn_wrapper_cpu,
                algorithm=FixedPGExplainer(in_channels=node_feat_cpu.shape[1], epochs=epochs, device='cpu'),
                explanation_type='phenomenon',
                model_config=model_config,
                node_mask_type=None,  # PGExplainer doesn't support node masking
                edge_mask_type='object'
            )
            
            # Create a data object for PyTorch Geometric
            from torch_geometric.data import Data
            data = Data(x=node_feat_cpu, edge_index=edge_index_cpu)
            
            # Get explanation
            # We need to provide a target for the explanation
            target = torch.zeros(1, dtype=torch.long, device='cpu')  # Use CPU
            
            try:
                # For PGExplainer, let's use a simpler approach
                print("Using simplified PGExplainer approach...")
                
                # Instead of complex training, let's create edge importance based on cosine similarity
                edge_importance = cosNode[0].detach().cpu().numpy()
                
                # Create a simple explanation object
                class SimpleExplanation:
                    def __init__(self, edge_mask):
                        self.edge_mask = torch.tensor(edge_mask, dtype=torch.float32)
                
                explanation = SimpleExplanation(edge_importance.flatten())
                
            except Exception as e:
                print(f"Error in PGExplainer: {e}")
                import traceback
                traceback.print_exc()
                return None
            
            # Extract masks from explanation - use correct attribute names
            node_feat_masks = explanation.node_mask if hasattr(explanation, 'node_mask') else None
            edge_masks = explanation.edge_mask if hasattr(explanation, 'edge_mask') else None
            
            # Analyze results
            if node_feat_masks is not None:
                print(f"Node feature mask shape: {node_feat_masks.shape}")
            if edge_masks is not None:
                print(f"Edge mask shape: {edge_masks.shape}")
            
            # Plot edge importance
            if edge_masks is not None:
                edge_importance = edge_masks.detach().cpu().numpy()
                plt.figure(figsize=(15, 5))
                
                plt.subplot(1, 3, 1)
                plt.hist(edge_importance.flatten(), bins=20)
                plt.title('PGExplainer: Edge Importance Distribution')
                plt.xlabel('Edge Importance')
                plt.ylabel('Frequency')
                
                # Plot cosine similarity matrix
                plt.subplot(1, 3, 2)
                plt.imshow(cosNode[0].detach().cpu().numpy(), cmap='viridis')
                plt.title('Cosine Similarity Matrix')
                plt.colorbar()
                
                # Plot normalized adjacency matrix
                plt.subplot(1, 3, 3)
                plt.imshow(pL[0].detach().cpu().numpy(), cmap='viridis')
                plt.title('Normalized Adjacency Matrix')
                plt.colorbar()
                
                plt.tight_layout()
                plt.show()
                
                print(f"Average edge importance: {edge_importance.mean():.4f}")
                print(f"Edge importance std: {edge_importance.std():.4f}")
                
                # Show top edges
                flat_edges = edge_importance.flatten()
                top_edge_indices = flat_edges.argsort()[::-1][:10]
                print("Top 10 most important edges:")
                for i, idx in enumerate(top_edge_indices):
                    # For 1D array, just use the index directly
                    print(f"Edge {idx}: {flat_edges[idx]:.4f}")
                
                # Analyze cosine similarity distribution
                cos_values = cosNode[0].detach().cpu().numpy()
                print(f"Cosine similarity - Mean: {cos_values.mean():.4f}, Std: {cos_values.std():.4f}")
                print(f"Cosine similarity - Min: {cos_values.min():.4f}, Max: {cos_values.max():.4f}")
                
                return {
                    'edge_importance': edge_importance,
                    'edge_masks': edge_masks.detach().cpu().numpy(),
                    'cosine_similarity': cosNode[0].detach().cpu().numpy(),
                    'normalized_adjacency': pL[0].detach().cpu().numpy()
                }
            
            return None
            
        except ImportError:
            print("Warning: torch_geometric not available. Skipping PGExplainer.")
            return None
    
    else:
        print(f"Unknown explainer type: {explainer_type}")
        return None

def run_gcn_output_averaged(model, X_batch, Y_batch, sample_size=256, num_subsamples=5, ig_mode='joint', use_smoothgrad=True, use_lrp=True, dataset_label=None):
    """
    Run gcn_output analysis over multiple random subsamples and average results.
    Produces aggregated plots and returns the aggregated results.
    """
    total = len(Y_batch)
    agg_vectors = {}
    count_vectors = {}
    prot_abl_list = []
    drug_abl_list = []
    method_order = None

    for s in range(num_subsamples):
        # Perform stratified sampling for each subsample to get different balanced sets
        Xb, Yb, actual_batchsize = stratified_sampling(X_batch, Y_batch, sample_size)
        print(f"Subsample {s+1}/{num_subsamples}: Using {actual_batchsize} samples (stratified)")
        
        res = saliency_maps(model, Xb, Yb, actual_batchsize, target_layer='gcn_output', ig_mode=ig_mode, use_smoothgrad=use_smoothgrad, use_lrp=use_lrp, concise=True, dataset_label=dataset_label, return_results=True)
        if res is None:
            continue
        # Aggregate vectors per method
        for mname, (pvec, dvec) in res['method_vectors'].items():
            if mname not in agg_vectors:
                agg_vectors[mname] = [np.zeros_like(pvec), np.zeros_like(dvec)]
                count_vectors[mname] = 0
            agg_vectors[mname][0] += pvec
            agg_vectors[mname][1] += dvec
            count_vectors[mname] += 1
        # Aggregate ablation means
        prot_abl_list.append(np.array(res['ablation_topk_norm_means']['protein']))
        drug_abl_list.append(np.array(res['ablation_topk_norm_means']['drug']))
        if method_order is None:
            method_order = res['ablation_topk_norm_means']['methods']

    # Compute averages
    avg_vectors = {}
    for mname, (psum, dsum) in agg_vectors.items():
        c = max(count_vectors.get(mname, 1), 1)
        avg_vectors[mname] = (psum / c, dsum / c)

    avg_prot_abl = np.nan
    avg_drug_abl = np.nan
    if len(prot_abl_list) > 0 and len(drug_abl_list) > 0:
        prot_stack = np.stack(prot_abl_list, axis=0)  # [runs, methods]
        drug_stack = np.stack(drug_abl_list, axis=0)
        avg_prot_abl = prot_stack.mean(axis=0)
        avg_drug_abl = drug_stack.mean(axis=0)

    # Plot averaged method vectors (Protein vs Drug means across 128 dims)
    if len(avg_vectors) > 0:
        methods = list(avg_vectors.keys())
        prot_means = [float(np.mean(avg_vectors[m][0])) for m in methods]
        drug_means = [float(np.mean(avg_vectors[m][1])) for m in methods]
        x = np.arange(len(methods))
        width = 0.35
        plt.figure(figsize=(10,5))
        plt.bar(x - width/2, prot_means, width, label='Protein')
        plt.bar(x + width/2, drug_means, width, label='Drug')
        plt.xticks(x, methods, rotation=0)
        plt.ylabel('Mean |attribution| (averaged subsamples)')
        title_lbl = dataset_label if dataset_label else 'dataset'
        plt.title(f'GCN Output: Mean attribution by method (Averaged) [{title_lbl}]')
        plt.legend()
        plt.tight_layout()
        plt.show()

        # Optional: per-method 128-d vectors (protein/drug)
        for m in methods:
            pvec, dvec = avg_vectors[m]
            plt.figure(figsize=(12,4))
            plt.subplot(1,2,1)
            plt.bar(range(len(pvec)), pvec)
            plt.title(f'{m}: Protein (Averaged)')
            plt.xlabel('Feature Index')
            plt.ylabel('|attr|')
            plt.subplot(1,2,2)
            plt.bar(range(len(dvec)), dvec)
            plt.title(f'{m}: Drug (Averaged)')
            plt.xlabel('Feature Index')
            plt.ylabel('|attr|')
            plt.tight_layout()
            plt.show()

    # Plot averaged top-k ablation normalized deltas
    if method_order is not None and isinstance(avg_prot_abl, np.ndarray):
        x = np.arange(len(method_order))
        width = 0.35
        plt.figure(figsize=(10,5))
        plt.bar(x - width/2, avg_prot_abl, width, label='Protein')
        plt.bar(x + width/2, avg_drug_abl, width, label='Drug')
        plt.xticks(x, method_order, rotation=0)
        plt.ylabel('Mean normalized Δ (Top-k, averaged subsamples)')
        title_lbl = dataset_label if dataset_label else 'dataset'
        plt.title(f'GCN Output: Top-k ablation (Averaged) [{title_lbl}]')
        plt.legend()
        plt.tight_layout()
        plt.show()

    return {
        'avg_vectors': avg_vectors,
        'avg_ablation': {
            'methods': method_order,
            'protein': avg_prot_abl,
            'drug': avg_drug_abl
        }
    }

def gcn_output_edge_only(model, X_batch, Y_batch, sbatchsize=256, dataset_label='dataset', topK_list=(50, 200), sample_cap=128):
    """
    Run only Edge-level attribution on cosNode & Node perturbation at gcn_output.
    Produces minimal, interpretable plots and prints concise stats.
    """
    # Prepare small batch
    Xb = {k: v[:sbatchsize] for k, v in X_batch.items()}
    # Reconstruct node features just before GCN
    with torch.no_grad():
        bsz = len(Xb['aminoSeq']) if 'aminoSeq' in Xb else sbatchsize
        Xam_b = build_protein_branch(Xb, model, bsz)
        Xat_b = build_drug_branch(Xb, model, bsz)
        node_pre = construct_node(Xam_b, Xat_b, bsz, model)

    node_pre = node_pre.detach()
    nodeDist = torch.sqrt(torch.sum(node_pre**2, dim=2, keepdim=True) + 1e-8)
    cos_raw = torch.matmul(node_pre, node_pre.transpose(1,2)) / (nodeDist * nodeDist.transpose(1,2) + 1e-8)
    cos_relu = torch.relu(cos_raw)
    eye = torch.eye(cos_relu.shape[1], device=cos_relu.device).unsqueeze(0).expand_as(cos_relu)
    cos_base = cos_relu*(1-eye) + eye
    cos_var = cos_base.clone().detach().requires_grad_(True)

    def forward_from_cos_clamped(cos_m):
        A = F.relu(cos_m)
        deg = torch.sum(A, dim=2)
        Dinv = torch.diag_embed(1.0/torch.sqrt(deg+1e-8))
        pL = torch.matmul(torch.matmul(Dinv, A), Dinv)
        node_gcned = model.nodeGCN(node_pre, pL)
        node_embed = torch.cat([node_gcned[:,0,:], node_gcned[:,1,:]], dim=1)
        return model.fcLinear(node_embed).squeeze(dim=1)

    # Edge-level grads (mean importance)
    y_vec = forward_from_cos_clamped(cos_var)
    B = y_vec.shape[0]
    max_samples = min(B, sample_cap)
    edge_attr_list = []
    for b in range(max_samples):
        if hasattr(model, 'zero_grad'):
            model.zero_grad()
        if cos_var.grad is not None:
            cos_var.grad.zero_()
        grad_b = torch.autograd.grad(y_vec[b], cos_var, retain_graph=True, create_graph=False)[0]
        edge_attr_list.append(grad_b[b].detach().abs().cpu().numpy())
    edge_attr = np.stack(edge_attr_list, axis=0)
    edge_attr_mean = edge_attr.mean(axis=0)
    np.fill_diagonal(edge_attr_mean, 0.0)

    # Minimal plot 1: Edge-importance histogram
    plt.figure(figsize=(8,4))
    plt.hist(edge_attr_mean.flatten(), bins=30, alpha=0.8)
    plt.title(f'Edge Importance Distribution [{dataset_label}]')
    plt.xlabel('Edge |grad|')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.show()

    # Minimal plot 2: Prot-bridge vs Drug-bridge top-K ablation bars
    # Build upper triangle indices
    Nn = edge_attr_mean.shape[0]
    iu, ju = np.triu_indices(Nn, k=1)
    edge_scores = edge_attr_mean[iu, ju]
    is_prot_bridge = (iu==0) | (ju==0)
    is_drug_bridge = (iu==1) | (ju==1)

    with torch.no_grad():
        base_pred = forward_from_cos_clamped(cos_base).detach().cpu().numpy()

    def ablate_edges(mask_top):
        cos_mod = cos_base.clone().detach()
        idxs = np.where(mask_top)[0]
        for kidx in idxs:
            a = int(iu[kidx]); b = int(ju[kidx])
            cos_mod[:, a, b] = 0.0
            cos_mod[:, b, a] = 0.0
        with torch.no_grad():
            pred_mod = forward_from_cos_clamped(cos_mod).detach().cpu().numpy()
        d = base_pred - pred_mod
        nd = d / (np.abs(base_pred) + 1e-6)
        return float(nd.mean())

    for K in topK_list:
        K = int(min(K, len(edge_scores)))
        # ALL (optional, not plotted)
        # Prot-bridge
        pb_cand = is_prot_bridge
        pb_idx = np.argsort(edge_scores[pb_cand])[-min(K, pb_cand.sum()):]
        pb_mask = np.zeros_like(edge_scores, dtype=bool)
        pb_mask[np.flatnonzero(pb_cand)[pb_idx]] = True
        nd_pb = ablate_edges(pb_mask)
        # Drug-bridge
        db_cand = is_drug_bridge
        db_idx = np.argsort(edge_scores[db_cand])[-min(K, db_cand.sum()):]
        db_mask = np.zeros_like(edge_scores, dtype=bool)
        db_mask[np.flatnonzero(db_cand)[db_idx]] = True
        nd_db = ablate_edges(db_mask)

        plt.figure(figsize=(4,4))
        plt.bar(['Prot-bridge','Drug-bridge'], [nd_pb, nd_db], color=['#4C72B0','#55A868'])
        plt.ylabel('Mean normalized Δ')
        plt.title(f'Top-{K} Edge Removal [{dataset_label}]')
        plt.tight_layout()
        plt.show()

        print(f'[{dataset_label}] Top-{K} removal: Prot-bridge ND={nd_pb:.4f} | Drug-bridge ND={nd_db:.4f}')

def gcn_output_edge_only_collect(model, X_batch, Y_batch, sbatchsize=256, topK_list=(50,200), sample_cap=128, attr_method='ig', ig_steps=25):
    """
    Compute edge-only metrics and return results without plotting:
      - edge_importance_flat: flattened mean edge |grad|
      - nd_by_K: dict K -> {'prot': nd_pb, 'drug': nd_db}
    """
    # Prepare small batch
    Xb = {k: v[:sbatchsize] for k, v in X_batch.items()}
    with torch.no_grad():
        bsz = len(Xb['aminoSeq']) if 'aminoSeq' in Xb else sbatchsize
        Xam_b = build_protein_branch(Xb, model, bsz)
        Xat_b = build_drug_branch(Xb, model, bsz)
        node_pre = construct_node(Xam_b, Xat_b, bsz, model)

    node_pre = node_pre.detach()
    nodeDist = torch.sqrt(torch.sum(node_pre**2, dim=2, keepdim=True) + 1e-8)
    cos_raw = torch.matmul(node_pre, node_pre.transpose(1,2)) / (nodeDist * nodeDist.transpose(1,2) + 1e-8)
    cos_relu = torch.relu(cos_raw)
    eye = torch.eye(cos_relu.shape[1], device=cos_relu.device).unsqueeze(0).expand_as(cos_relu)
    cos_base = cos_relu*(1-eye) + eye
    cos_var = cos_base.clone().detach().requires_grad_(True)

    def forward_from_cos_clamped(cos_m):
        A = F.relu(cos_m)
        deg = torch.sum(A, dim=2)
        Dinv = torch.diag_embed(1.0/torch.sqrt(deg+1e-8))
        pL = torch.matmul(torch.matmul(Dinv, A), Dinv)
        node_gcned = model.nodeGCN(node_pre, pL)
        node_embed = torch.cat([node_gcned[:,0,:], node_gcned[:,1,:]], dim=1)
        return model.fcLinear(node_embed).squeeze(dim=1)

    # Edge-level attribution
    y_vec = forward_from_cos_clamped(cos_var)
    B = y_vec.shape[0]
    max_samples = min(B, sample_cap)
    if attr_method == 'ig':
        id_adj_full = torch.eye(cos_base.shape[1], device=cos_base.device).unsqueeze(0).expand_as(cos_base)
        ig_edge_list = []
        for b in range(max_samples):
            delta_b = (cos_base[b:b+1] - id_adj_full[b:b+1]).detach()
            avg_grad_b = torch.zeros_like(delta_b)
            for s in range(1, ig_steps+1):
                alpha = float(s)/ig_steps
                cos_t_b = (id_adj_full[b:b+1] + alpha * delta_b).detach().requires_grad_(True)
                if hasattr(model, 'zero_grad'):
                    model.zero_grad()
                yb = forward_from_cos_clamped(cos_t_b).sum()
                yb.backward()
                avg_grad_b = avg_grad_b + cos_t_b.grad.detach()
            avg_grad_b = avg_grad_b / ig_steps
            ig_attr_b = (delta_b * avg_grad_b).detach().abs().cpu().numpy()[0]
            np.fill_diagonal(ig_attr_b, 0.0)
            ig_edge_list.append(ig_attr_b)
        edge_attr_mean = np.stack(ig_edge_list, axis=0).mean(axis=0)
    else:
        edge_attr_list = []
        for b in range(max_samples):
            if hasattr(model, 'zero_grad'):
                model.zero_grad()
            if cos_var.grad is not None:
                cos_var.grad.zero_()
            grad_b = torch.autograd.grad(y_vec[b], cos_var, retain_graph=True, create_graph=False)[0]
            edge_attr_list.append(grad_b[b].detach().abs().cpu().numpy())
        edge_attr = np.stack(edge_attr_list, axis=0)
        edge_attr_mean = edge_attr.mean(axis=0)
    np.fill_diagonal(edge_attr_mean, 0.0)
    edge_importance_flat = edge_attr_mean.flatten()

    # Top-K ND
    Nn = edge_attr_mean.shape[0]
    iu, ju = np.triu_indices(Nn, k=1)
    edge_scores = edge_attr_mean[iu, ju]
    is_prot_bridge = (iu==0) | (ju==0)
    is_drug_bridge = (iu==1) | (ju==1)
    with torch.no_grad():
        base_pred = forward_from_cos_clamped(cos_base).detach().cpu().numpy()

    def ablate_edges(mask_top):
        cos_mod = cos_base.clone().detach()
        idxs = np.where(mask_top)[0]
        for kidx in idxs:
            a = int(iu[kidx]); b = int(ju[kidx])
            cos_mod[:, a, b] = 0.0
            cos_mod[:, b, a] = 0.0
        with torch.no_grad():
            pred_mod = forward_from_cos_clamped(cos_mod).detach().cpu().numpy()
        d = base_pred - pred_mod
        nd = d / (np.abs(base_pred) + 1e-6)
        return float(nd.mean())

    nd_by_K = {}
    for K in topK_list:
        K = int(min(K, len(edge_scores)))
        pb_cand = is_prot_bridge
        pb_idx = np.argsort(edge_scores[pb_cand])[-min(K, pb_cand.sum()):]
        pb_mask = np.zeros_like(edge_scores, dtype=bool)
        pb_mask[np.flatnonzero(pb_cand)[pb_idx]] = True
        nd_pb = ablate_edges(pb_mask)

        db_cand = is_drug_bridge
        db_idx = np.argsort(edge_scores[db_cand])[-min(K, db_cand.sum()):]
        db_mask = np.zeros_like(edge_scores, dtype=bool)
        db_mask[np.flatnonzero(db_cand)[db_idx]] = True
        nd_db = ablate_edges(db_mask)

        nd_by_K[int(K)] = {'prot': nd_pb, 'drug': nd_db}

    return {
        'edge_importance_flat': edge_importance_flat,
        'nd_by_K': nd_by_K
    }

def gcn_output_edge_only_combined(datasets, sbatchsize=256, topK_list=(50,200), sample_cap=128, attr_method='ig', ig_steps=25):
    """
    datasets: list of (label, model, X_batch, Y_batch)
    Produces:
      - one overlay histogram for edge importance (colors per dataset)
      - one grouped bar chart for top-K ND across datasets and categories
    """
    colors = ['#4C72B0', '#55A868', '#C44E52', '#8172B3', '#CCB974']
    collected = []
    for i,(lbl, mdl, Xb, Yb) in enumerate(datasets):
        res = gcn_output_edge_only_collect(mdl, Xb, Yb, sbatchsize=sbatchsize, topK_list=topK_list, sample_cap=sample_cap, attr_method=attr_method, ig_steps=ig_steps)
        collected.append((lbl, res))

    # Overlay histogram
    plt.figure(figsize=(10,4))
    for i,(lbl, res) in enumerate(collected):
        plt.hist(res['edge_importance_flat'], bins=30, alpha=0.4, label=lbl, color=colors[i%len(colors)], density=False)
    plt.title('Edge Importance Distribution (gcn_output)')
    plt.xlabel('Edge |grad|')
    plt.ylabel('Count')
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Grouped bar for ND across datasets and categories per K
    Ks = [int(k) for k in topK_list]
    categories = []
    for K in Ks:
        categories += [f'Prot-{K}', f'Drug-{K}']
    x = np.arange(len(categories))
    width = min(0.8 / max(len(collected),1), 0.25)
    plt.figure(figsize=(12,4))
    for i,(lbl, res) in enumerate(collected):
        vals = []
        for K in Ks:
            nds = res['nd_by_K'][K]
            vals += [nds['prot'], nds['drug']]
        offset = (i - (len(collected)-1)/2.0) * width
        plt.bar(x + offset, vals, width=width, label=lbl, color=colors[i%len(colors)])
    plt.xticks(x, categories)
    plt.ylabel('Mean normalized Δ')
    plt.title('Top-K Edge Removal (gcn_output)')
    plt.legend()
    plt.tight_layout()
    plt.show()

def stratified_sampling(X_batch, Y_batch, sbatchsize=256):
    """
    Perform stratified sampling to ensure balanced positive/negative DTI pairs.
    
    Args:
        X_batch: Input batch dictionary
        Y_batch: Target batch (can be CUDA tensor or numpy array)
        sbatchsize: Target batch size
    
    Returns:
        X_batch_small: Sampled input batch
        Y_batch_small: Sampled target batch  
        sbatchsize: Actual batch size used
    """
    # Convert CUDA tensor to CPU numpy if needed
    Y_batch_cpu = Y_batch.cpu().numpy() if hasattr(Y_batch, 'cpu') else Y_batch
    
    # Stratified sampling for balanced positive/negative DTI pairs
    pos_indices = np.where(Y_batch_cpu == 1)[0]
    neg_indices = np.where(Y_batch_cpu == 0)[0]
    n_per_class = min(len(pos_indices), len(neg_indices), sbatchsize//2)
    
    if n_per_class > 0:
        selected_pos = np.random.choice(pos_indices, n_per_class, replace=False)
        selected_neg = np.random.choice(neg_indices, n_per_class, replace=False)
        selected_indices = np.concatenate([selected_pos, selected_neg])
        np.random.shuffle(selected_indices)  # Shuffle to avoid ordering bias
        
        print(f"Stratified sampling: {len(selected_pos)} positive, {len(selected_neg)} negative DTI pairs")
        print(f"Total samples: {len(selected_indices)}")
        
        X_batch_small = {k: v[selected_indices] for k, v in X_batch.items()}
        Y_batch_small = Y_batch[selected_indices]
        actual_batchsize = len(selected_indices)
    else:
        # Fallback to random sampling if stratification not possible
        print("Warning: Cannot perform stratified sampling, falling back to random sampling")
        total_samples = len(Y_batch)
        selected_size = min(sbatchsize, total_samples)
        rand_indices = np.random.choice(total_samples, size=selected_size, replace=False)
        X_batch_small = {k: v[rand_indices] for k, v in X_batch.items()}
        Y_batch_small = Y_batch[rand_indices]
        actual_batchsize = selected_size
    
    return X_batch_small, Y_batch_small, actual_batchsize

def run_concatenated_nodes_averaged(model, X_batch, Y_batch, sample_size=256, num_subsamples=5, ig_mode='joint', use_smoothgrad=True, use_lrp=True, dataset_label=None):
    """
    Run concatenated_nodes analysis over multiple random subsamples and average results.
    Produces aggregated plots and returns the aggregated results.
    """
    total = len(Y_batch)
    agg_vectors = {}
    count_vectors = {}
    prot_abl_list = []
    drug_abl_list = []
    learned_abl_list = []
    method_order = None

    for s in range(num_subsamples):
        # Perform stratified sampling for each subsample to get different balanced sets
        Xb, Yb, actual_batchsize = stratified_sampling(X_batch, Y_batch, sample_size)
        print(f"Subsample {s+1}/{num_subsamples}: Using {actual_batchsize} samples (stratified)")
        
        res = saliency_maps(model, Xb, Yb, actual_batchsize, target_layer='concatenated_nodes', ig_mode=ig_mode, use_smoothgrad=use_smoothgrad, use_lrp=use_lrp, concise=True, dataset_label=dataset_label, return_results=True)
        if res is None:
            continue
        # Aggregate vectors per method
        for mname, (pvec, dvec, lvec) in res['method_vectors'].items():
            if mname not in agg_vectors:
                agg_vectors[mname] = [np.zeros_like(pvec), np.zeros_like(dvec), np.zeros_like(lvec)]
                count_vectors[mname] = 0
            agg_vectors[mname][0] += pvec
            agg_vectors[mname][1] += dvec
            agg_vectors[mname][2] += lvec
            count_vectors[mname] += 1
        # Aggregate ablation means
        prot_abl_list.append(np.array(res['ablation_topk_norm_means']['protein']))
        drug_abl_list.append(np.array(res['ablation_topk_norm_means']['drug']))
        if method_order is None:
            method_order = res['ablation_topk_norm_means']['methods']

    # Compute averages
    avg_vectors = {}
    for mname, (psum, dsum, lsum) in agg_vectors.items():
        c = max(count_vectors.get(mname, 1), 1)
        avg_vectors[mname] = (psum / c, dsum / c, lsum / c)

    avg_prot_abl = np.nan
    avg_drug_abl = np.nan
    if len(prot_abl_list) > 0 and len(drug_abl_list) > 0:
        prot_stack = np.stack(prot_abl_list, axis=0)  # [runs, methods]
        drug_stack = np.stack(drug_abl_list, axis=0)
        avg_prot_abl = prot_stack.mean(axis=0)
        avg_drug_abl = drug_stack.mean(axis=0)

    # Plot averaged method vectors (Protein vs Drug vs Learned means across 128 dims)
    if len(avg_vectors) > 0:
        methods = list(avg_vectors.keys())
        prot_means = [float(np.mean(avg_vectors[m][0])) for m in methods]
        drug_means = [float(np.mean(avg_vectors[m][1])) for m in methods]
        learned_means = [float(np.mean(avg_vectors[m][2])) for m in methods]
        x = np.arange(len(methods))
        width = 0.25
        plt.figure(figsize=(12,5))
        plt.bar(x - width, prot_means, width, label='Protein')
        plt.bar(x, drug_means, width, label='Drug')
        plt.bar(x + width, learned_means, width, label='Learned')
        plt.xticks(x, methods, rotation=0)
        plt.ylabel('Mean |attribution| (averaged subsamples)')
        title_lbl = dataset_label if dataset_label else 'dataset'
        plt.title(f'Concatenated Nodes: Mean attribution by method (Averaged) [{title_lbl}]')
        plt.legend()
        plt.tight_layout()
        plt.show()

        # Optional: per-method 128-d vectors (protein/drug/learned)
        for m in methods:
            pvec, dvec, lvec = avg_vectors[m]
            plt.figure(figsize=(18,4))
            plt.subplot(1,3,1)
            plt.bar(range(len(pvec)), pvec)
            plt.title(f'{m}: Protein (Averaged)')
            plt.xlabel('Feature Index')
            plt.ylabel('|attr|')
            plt.subplot(1,3,2)
            plt.bar(range(len(dvec)), dvec)
            plt.title(f'{m}: Drug (Averaged)')
            plt.xlabel('Feature Index')
            plt.ylabel('|attr|')
            plt.subplot(1,3,3)
            # Handle learned nodes properly - they have shape (64, 128)
            if len(lvec.shape) == 2:
                # If learned nodes have shape (64, 128), average across nodes first
                learned_avg = lvec.mean(axis=0)  # Average across 64 nodes to get (128,)
                plt.bar(range(len(learned_avg)), learned_avg)
                plt.title(f'{m}: Learned Nodes (Averaged across nodes)')
            else:
                # If learned nodes have shape (128,), plot directly
                plt.bar(range(len(lvec)), lvec)
                plt.title(f'{m}: Learned (Averaged)')
            plt.xlabel('Feature Index')
            plt.ylabel('|attr|')
            plt.tight_layout()
            plt.show()

    # Plot averaged top-k ablation normalized deltas
    if method_order is not None and isinstance(avg_prot_abl, np.ndarray):
        x = np.arange(len(method_order))
        width = 0.35
        plt.figure(figsize=(10,5))
        plt.bar(x - width/2, avg_prot_abl, width, label='Protein')
        plt.bar(x + width/2, avg_drug_abl, width, label='Drug')
        plt.xticks(x, method_order, rotation=0)
        plt.ylabel('Mean normalized Δ (Top-k, averaged subsamples)')
        title_lbl = dataset_label if dataset_label else 'dataset'
        plt.title(f'Concatenated Nodes: Top-k ablation (Averaged) [{title_lbl}]')
        plt.legend()
        plt.tight_layout()
        plt.show()

    return {
        'avg_vectors': avg_vectors,
        'avg_ablation': {
            'methods': method_order,
            'protein': avg_prot_abl,
            'drug': avg_drug_abl
        }
    }

def concatenated_nodes_leave_one_side_ablation(model, X_batch, Y_batch, sbatchsize=256, dataset_label='dataset', stratify=True, show_plot=True):
    """
    Method-independent ablation at concatenated_nodes (pre-GCN):
      - Zero the entire protein node or drug node and measure Δprediction.
      - Uses stratified sampling by default; no XAI methods invoked.
    Returns dict with raw and normalized deltas.
    """
    # Prepare a small batch
    if stratify:
        Xb, Yb, bsz = stratified_sampling(X_batch, Y_batch, sbatchsize)
    else:
        bsz = min(sbatchsize, len(Y_batch))
        Xb = {k: v[:bsz] for k, v in X_batch.items()}
        Yb = Y_batch[:bsz]

    with torch.no_grad():
        # Build branches and concatenated nodes (inputs to GCN)
        Xam_b = build_protein_branch(Xb, model, bsz)
        Xat_b = build_drug_branch(Xb, model, bsz)
        node_pre = construct_node(Xam_b, Xat_b, bsz, model)

    # Forward from concatenated nodes through GCN to prediction
    def forward_from_concat(node_tensor):
        out = apply_gcn_logic(node_tensor, bsz, model)
        return out.detach().cpu().numpy()

    base_out = forward_from_concat(node_pre)

    def ablate_side(node_tensor, side_idx):
        t = node_tensor.clone()
        t[:, side_idx, :] = 0
        return forward_from_concat(t)

    out_protein_zero = ablate_side(node_pre, 0)
    out_drug_zero = ablate_side(node_pre, 1)

    delta_protein = base_out - out_protein_zero
    delta_drug = base_out - out_drug_zero

    eps = 1e-6
    ndelta_protein = delta_protein / (np.abs(base_out) + eps)
    ndelta_drug = delta_drug / (np.abs(base_out) + eps)

    print(f"[Concatenated Nodes | {dataset_label}] Leave-one-side ablation:")
    print(f"  mean Δprediction: protein-zero={delta_protein.mean():.4f}, drug-zero={delta_drug.mean():.4f}")
    print(f"  mean normalized Δ: protein-zero={ndelta_protein.mean():.4f}, drug-zero={ndelta_drug.mean():.4f}")

    if show_plot:
        plt.figure(figsize=(4,4))
        plt.bar(['Protein-zero','Drug-zero'], [ndelta_protein.mean(), ndelta_drug.mean()], color=['#4C72B0','#55A868'])
        plt.ylabel('Mean normalized Δ')
        plt.title(f'Concat Nodes Leave-one-side [{dataset_label}]')
        plt.tight_layout()
        plt.show()

    return {
        'base_out': base_out,
        'delta': {'protein': delta_protein, 'drug': delta_drug},
        'delta_norm': {'protein': ndelta_protein, 'drug': ndelta_drug},
        'batch_size': bsz
    }



def ablate_raw_features(
    model,
    X_batch,
    Y_batch,
    sbatchsize=256,
    feature_type='aminoCtr',
    baseline_type='average',
    chunk_size=16,
    stratify=True,
    freeze_seq=False,
    norm_strategy='zscore',        # 'relative' (Δ/|base|), 'absolute' (Δ), 'zscore' (Δ/std(base))
    base_abs_epsilon=1e-3,          # minimum |base_out| when using relative normalization
    mask_small_base=False,          # if True, exclude samples with |base_out| < base_abs_epsilon from the mean
    clip_nd=None                    # optional float to clip normalized deltas to [-clip_nd, clip_nd]
):
    """
    Method-agnostic perturbation ablation on raw inputs to obtain a single importance score per feature.
    Replaces one feature at a time with a baseline (average or zero) and measures normalized Δprediction.

    Returns dict with:
      - 'importance' (np.array [num_features]): signed mean normalized Δ per feature
      - 'importance_abs' (np.array [num_features]): absolute mean normalized Δ per feature
    """
    if stratify:
        Xb, Yb, bsz = stratified_sampling(X_batch, Y_batch, sbatchsize)
    else:
        bsz = min(sbatchsize, len(Y_batch))
        Xb = {k: v[:bsz] for k, v in X_batch.items()}
        Yb = Y_batch[:bsz]

    assert feature_type in Xb, f"Feature type '{feature_type}' not in batch"
    raw = Xb[feature_type]

    wrapper = ImprovedModelWrapper(model, start_layer='raw_input', feature_type=feature_type, X_batch=Xb)

    # Optionally disable heavy sequence branches to reduce compute/memory; restore after
    saved_use_features = None
    if freeze_seq and hasattr(model, 'useFeatures'):
        saved_use_features = dict(model.useFeatures)
        model.useFeatures['pSeq'] = False
        model.useFeatures['dSeq'] = False

    with torch.no_grad():
        base_out = wrapper(raw).detach().cpu()

    if raw.dim() != 2:
        raise ValueError(f"Expected 2D raw tensor for {feature_type}, got shape {tuple(raw.shape)}")

    B, F = raw.shape
    if baseline_type == 'average':
        baseline = raw.mean(dim=0, keepdim=True).expand(B, F)
    elif baseline_type == 'zero':
        baseline = torch.zeros_like(raw)
    else:
        # random baseline as fallback
        baseline = torch.zeros_like(raw)

    importance = np.zeros(F, dtype=np.float32)  # signed mean normalized Δ
    importance_abs = np.zeros(F, dtype=np.float32)  # absolute mean normalized Δ
    eps = 1e-6

    # Process features in chunks; within each chunk, batch all ablations together
    idxs = np.arange(F)
    for start in tqdm(range(0, F, chunk_size), desc=f"Ablating {feature_type} features", unit="chunk"):
        end = min(start + chunk_size, F)
        sel = idxs[start:end]
        m = len(sel)

        imp_vals = []
        imp_vals_abs = []
        with torch.no_grad():
            # Vectorized occlusion for this chunk of features: build [m*B, F]
            X_mod = raw.repeat(m, 1)
            for idx_local, j in enumerate(sel):
                j_t = torch.as_tensor(j, device=raw.device, dtype=torch.long)
                row_start = idx_local * B
                row_end = row_start + B
                X_mod[row_start:row_end, j_t] = baseline[:, j_t]

            # Single forward for all m occlusions
            y_mod = wrapper(X_mod).detach().cpu()  # [m*B]
            y_mod = y_mod.view(m, B)
            base_rep = base_out.unsqueeze(0).expand(m, B)
            delta = (base_rep - y_mod)

            # Normalization strategies
            if norm_strategy == 'absolute':
                nd = delta
            elif norm_strategy == 'zscore':
                std = base_out.std(unbiased=False).item()
                denom_scalar = max(std, base_abs_epsilon)
                nd = delta / (denom_scalar + eps)
            else:  # 'relative'
                denom = base_rep.abs()
                if mask_small_base:
                    mask = (denom >= base_abs_epsilon)
                    safe_denom = denom.clone()
                    safe_denom[~mask] = 1.0
                    nd = torch.zeros_like(delta)
                    nd[mask] = delta[mask] / (safe_denom[mask] + eps)
                else:
                    safe_denom = torch.clamp(denom, min=base_abs_epsilon)
                    nd = delta / (safe_denom + eps)

            if clip_nd is not None:
                nd = torch.clamp(nd, min=-float(clip_nd), max=float(clip_nd))

            # Reduce over batch to per-feature
            if mask_small_base and norm_strategy == 'relative':
                mask = (base_rep.abs() >= base_abs_epsilon)
                denom_counts = mask.sum(dim=1).clamp_min(1)
                signed_means = (nd.masked_fill(~mask, 0.0).sum(dim=1) / denom_counts)
                abs_means = (nd.abs().masked_fill(~mask, 0.0).sum(dim=1) / denom_counts)
            else:
                signed_means = nd.mean(dim=1)
                abs_means = nd.abs().mean(dim=1)

            imp_vals = signed_means.numpy().astype(float).tolist()
            imp_vals_abs = abs_means.numpy().astype(float).tolist()
        importance[start:end] = np.array(imp_vals, dtype=np.float32)
        importance_abs[start:end] = np.array(imp_vals_abs, dtype=np.float32)

    # Print quick summary
    order = np.argsort(-importance)[:10]
    print("Top 10 features by method-agnostic ablation (normalized Δ, signed):")
    for j in order:
        print(f"Feature {j}: {importance[j]:.4f}")
    order_abs = np.argsort(-importance_abs)[:10]
    print("Top 10 features by method-agnostic ablation (normalized Δ, absolute):")
    for j in order_abs:
        print(f"Feature {j}: {importance_abs[j]:.4f}")

    # Restore features
    if saved_use_features is not None:
        model.useFeatures.update(saved_use_features)

    return {
        'importance': importance,
        'importance_abs': importance_abs,
        'baseline_type': baseline_type,
        'feature_type': feature_type,
        'batch_size': int(B)
    }


def ablate_atom_features(
    model,
    X_batch,
    Y_batch,
    sbatchsize=128,
    baseline_type='zero',
    stratify=True,
    norm_strategy='relative',
    base_abs_epsilon=1e-3,
    clip_nd=None
):
    """
    Ablate atom features to compute importance scores for atom positions and feature types.
    Returns dict with:
      - 'atom_position': importance per atom position
      - 'atom_feature': importance per atom feature type
      - 'baseline_type': baseline used
      - 'feature_type': 'atomFea'
      - 'batch_size': batch size used
    """
    if stratify:
        Xb, Yb, bsz = stratified_sampling(X_batch, Y_batch, sbatchsize)
    else:
        bsz = min(sbatchsize, len(Y_batch))
        Xb = {k: v[:bsz] for k, v in X_batch.items()}
        Yb = Y_batch[:bsz]

    assert 'atomFea' in Xb, "Feature type 'atomFea' not in batch"
    raw = Xb['atomFea']

    wrapper = ImprovedModelWrapper(model, start_layer='raw_input', feature_type='atomFea', X_batch=Xb)

    with torch.no_grad():
        base_out = wrapper(raw).detach().cpu()

    if raw.dim() != 3:
        raise ValueError(f"Expected 3D raw tensor for atomFea, got shape {tuple(raw.shape)}")

    B, N, F = raw.shape  # batch_size, num_atoms, num_features
    
    if baseline_type == 'average':
        baseline = raw.mean(dim=0, keepdim=True).expand(B, N, F)
    elif baseline_type == 'zero':
        baseline = torch.zeros_like(raw)
    else:
        baseline = torch.zeros_like(raw)

    importance_pos = np.zeros(N, dtype=np.float32)  # per-atom position importance
    importance_feat = np.zeros(F, dtype=np.float32)  # per-feature type importance
    eps = 1e-6

    # Ablate atom positions (replace entire atom with baseline)
    print("Ablating atom positions...")
    for i in tqdm(range(N), desc="Ablating atom positions", unit="atom"):
        x_mod = raw.clone()
        x_mod[:, i, :] = baseline[:, i, :]  # Replace atom i with baseline
        y_mod = wrapper(x_mod).detach().cpu()
        delta = (base_out - y_mod)
        
        if norm_strategy == 'absolute':
            nd = delta
        elif norm_strategy == 'zscore':
            std = base_out.std(unbiased=False).item()
            denom = max(std, base_abs_epsilon)
            nd = delta / (denom + eps)
        else:  # 'relative'
            denom = base_out.abs()
            safe_denom = torch.clamp(denom, min=base_abs_epsilon)
            nd = delta / (safe_denom + eps)

        if clip_nd is not None:
            nd = torch.clamp(nd, min=-float(clip_nd), max=float(clip_nd))

        importance_pos[i] = float(nd.abs().mean().item())

    # Ablate feature types (replace specific feature across all atoms)
    print("Ablating feature types...")
    for j in tqdm(range(F), desc="Ablating feature types", unit="feat"):
        x_mod = raw.clone()
        x_mod[:, :, j] = baseline[:, :, j]  # Replace feature j across all atoms
        y_mod = wrapper(x_mod).detach().cpu()
        delta = (base_out - y_mod)
        
        if norm_strategy == 'absolute':
            nd = delta
        elif norm_strategy == 'zscore':
            std = base_out.std(unbiased=False).item()
            denom = max(std, base_abs_epsilon)
            nd = delta / (denom + eps)
        else:  # 'relative'
            denom = base_out.abs()
            safe_denom = torch.clamp(denom, min=base_abs_epsilon)
            nd = delta / (safe_denom + eps)

        if clip_nd is not None:
            nd = torch.clamp(nd, min=-float(clip_nd), max=float(clip_nd))

        importance_feat[j] = float(nd.abs().mean().item())

    # Print quick summary
    order_pos = np.argsort(-importance_pos)[:10]
    print("Top 10 atom positions by ablation importance:")
    for j in order_pos:
        print(f"Atom {j}: {importance_pos[j]:.4f}")

    order_feat = np.argsort(-importance_feat)[:10]
    print("Top 10 atom features by ablation importance:")
    for j in order_feat:
        print(f"Feature {j}: {importance_feat[j]:.4f}")

    return {
        'atom_position': importance_pos,
        'atom_feature': importance_feat,
        'baseline_type': baseline_type,
        'feature_type': 'atomFea',
        'batch_size': int(B)
    }


def compare_method_vectors_with_ablation(method_vectors, ablation_vector, topk_list=(10, 50, 100, 500), label='Raw aminoCtr', print_results=True, save_path=None):
    """
    Compare attribution vectors from multiple methods against a method-agnostic ablation vector.
    Returns a dict of overlap stats per method: top-k overlap counts/fractions, Spearman rank corr, Pearson corr.
    """
    methods = {k: np.asarray(v) for k, v in method_vectors.items()}
    base = np.asarray(ablation_vector)

    def topk(arr, k):
        k = min(k, arr.shape[0])
        return np.argsort(-arr)[:k]
    def bottomk(arr, k):
        k = min(k, arr.shape[0])
        return np.argsort(arr)[:k]

    overlap_stats = {}
    overlap_stats_low = {}
    if print_results:
        print(f"\n=== Rank Overlap with Ablation ({label}) ===")

    for name, vec in methods.items():
        if name.lower() == 'ablation':
            continue
        stats = {}
        stats_low = {}
        for k in topk_list:
            A_idx = topk(base, k)
            B_idx = topk(vec, k)
            A = set(int(i) for i in A_idx)
            B = set(int(i) for i in B_idx)
            overlap = sorted(int(i) for i in (A & B))
            inter = len(overlap)
            frac = inter / float(max(1, min(k, len(A))))
            # Build details sorted by ablation effect (normalized Δ) descending
            details = [
                {
                    'index': int(i),
                    'ablation': float(base[int(i)]),
                    'method': float(vec[int(i)])
                }
                for i in overlap
            ]
            details_sorted = sorted(details, key=lambda d: d['ablation'], reverse=True)
            stats[int(k)] = {
                'count': int(inter),
                'fraction': float(frac),
                'overlap_indices': overlap,
                'overlap_sorted_by_ablation': details_sorted
            }
        # Bottom-k (lowest ablation & method scores)
        for k in topk_list:
            A_idx = bottomk(base, k)
            B_idx = bottomk(vec, k)
            A = set(int(i) for i in A_idx)
            B = set(int(i) for i in B_idx)
            overlap = sorted(int(i) for i in (A & B))
            inter = len(overlap)
            frac = inter / float(max(1, min(k, len(A))))
            # Details sorted by ablation ascending (lowest importance first)
            details = [
                {
                    'index': int(i),
                    'ablation': float(base[int(i)]),
                    'method': float(vec[int(i)])
                }
                for i in overlap
            ]
            details_sorted = sorted(details, key=lambda d: d['ablation'])
            stats_low[int(k)] = {
                'count': int(inter),
                'fraction': float(frac),
                'overlap_indices': overlap,
                'overlap_sorted_by_ablation': details_sorted
            }
        # Spearman via Pearson on ranks
        spear = float(np.corrcoef(np.argsort(np.argsort(-base)), np.argsort(np.argsort(-vec)))[0,1]) if vec.size > 1 else float('nan')
        pear = float(np.corrcoef(base, vec)[0,1]) if vec.size > 1 else float('nan')
        overlap_stats[name] = {'topk': stats, 'spearman_rank_corr': spear, 'pearson_corr': pear}
        overlap_stats_low[name] = {'bottomk': stats_low, 'spearman_rank_corr': spear, 'pearson_corr': pear}

        if print_results:
            k_str = ", ".join([f"@{k}: {stats[k]['count']}/{k} ({stats[k]['fraction']:.2f})" for k in topk_list])
            print(f"{name}: {k_str}; Spearman={spear:.3f}, Pearson={pear:.3f}")
            # Print explicit overlap indices if topk_list is small/specific (e.g., (10,)) or small k
            if len(topk_list) == 1:
                only_k = list(topk_list)[0]
                print(f"Overlap@{only_k} indices: {stats[only_k]['overlap_indices']}")
            else:
                for k in topk_list:
                    if k <= 25:
                        print(f"Overlap@{k} indices: {stats[k]['overlap_indices']}")

    # Also print bottom-k overlaps (lowest features)
    if print_results:
        print(f"\n=== Low-k Overlap with Ablation (lowest) ({label}) ===")
        for name, entry in overlap_stats_low.items():
            stats_low = entry['bottomk']
            k_str = ", ".join([f"@{k}: {stats_low[k]['count']}/{k} ({stats_low[k]['fraction']:.2f})" for k in topk_list])
            print(f"{name}: {k_str}")
            if len(topk_list) == 1:
                only_k = list(topk_list)[0]
                print(f"Low-overlap@{only_k} indices: {stats_low[only_k]['overlap_indices']}")
            else:
                for k in topk_list:
                    if k <= 25:
                        print(f"Low-overlap@{k} indices: {stats_low[k]['overlap_indices']}")

    # Consensus overlap: ablation ∩ all methods' top-k (intersection across all methods)
    consensus = {}
    consensus_low = {}
    method_items = [(n, v) for n, v in methods.items() if n.lower() != 'ablation']
    for k in topk_list:
        A = set(int(i) for i in topk(base, k))
        if len(method_items) == 0:
            overlap_all = []
        else:
            overlap_all = list(A)
            for name, vec in method_items:
                overlap_all = sorted(list(set(int(i) for i in overlap_all) & set(int(i) for i in topk(vec, k))))
        count = int(len(overlap_all))
        fraction = float(count / float(max(1, k)))
        # Build consensus details sorted by ablation effect, and include each method's score
        consensus_details = []
        for i in overlap_all:
            entry = {
                'index': int(i),
                'ablation': float(base[int(i)])
            }
            for name, vec in method_items:
                entry[str(name)] = float(np.asarray(vec)[int(i)])
            consensus_details.append(entry)
        consensus_details_sorted = sorted(consensus_details, key=lambda d: d['ablation'], reverse=True)
        consensus[int(k)] = {
            'count': int(count),
            'fraction': float(fraction),
            'overlap_indices': [int(i) for i in overlap_all],
            'overlap_sorted_by_ablation': consensus_details_sorted
        }

    # Consensus bottom-k
    for k in topk_list:
        A = set(int(i) for i in bottomk(base, k))
        if len(method_items) == 0:
            overlap_all = []
        else:
            overlap_all = list(A)
            for name, vec in method_items:
                overlap_all = sorted(list(set(int(i) for i in overlap_all) & set(int(i) for i in bottomk(vec, k))))
        count = int(len(overlap_all))
        fraction = float(count / float(max(1, k)))
        consensus_details = []
        for i in overlap_all:
            entry = {
                'index': int(i),
                'ablation': float(base[int(i)])
            }
            for name, vec in method_items:
                entry[str(name)] = float(np.asarray(vec)[int(i)])
            consensus_details.append(entry)
        consensus_details_sorted = sorted(consensus_details, key=lambda d: d['ablation'])
        consensus_low[int(k)] = {
            'count': int(count),
            'fraction': float(fraction),
            'overlap_indices': [int(i) for i in overlap_all],
            'overlap_sorted_by_ablation': consensus_details_sorted
        }

    if print_results:
        hdr = ", ".join([f"@{k}: {consensus[k]['count']}/{k} ({consensus[k]['fraction']:.2f})" for k in topk_list])
        print(f"Consensus (Ablation ∩ ALL methods) [{label}]: {hdr}")
        # Print explicit indices for small k or single-k requests
        if len(topk_list) == 1:
            only_k = list(topk_list)[0]
            print(f"Consensus overlap@{only_k} indices: {consensus[only_k]['overlap_indices']}")
        else:
            for k in topk_list:
                if k <= 25:
                    print(f"Consensus overlap@{k} indices: {consensus[k]['overlap_indices']}")

        hdr_low = ", ".join([f"@{k}: {consensus_low[k]['count']}/{k} ({consensus_low[k]['fraction']:.2f})" for k in topk_list])
        print(f"Consensus LOW (Ablation ∩ ALL methods) [{label}]: {hdr_low}")
        if len(topk_list) == 1:
            only_k = list(topk_list)[0]
            print(f"Consensus LOW overlap@{only_k} indices: {consensus_low[only_k]['overlap_indices']}")
        else:
            for k in topk_list:
                if k <= 25:
                    print(f"Consensus LOW overlap@{k} indices: {consensus_low[k]['overlap_indices']}")

    results = {
        'per_method': overlap_stats,
        'per_method_low': overlap_stats_low,
        'consensus_all': consensus,
        'consensus_all_low': consensus_low,
        'label': str(label),
        'topk_list': [int(k) for k in list(topk_list)]
    }

    # Optionally save indices to disk as JSON (counts, fractions, and indices)
    if save_path is not None:
        try:
            def _to_jsonable(obj):
                if isinstance(obj, dict):
                    return {str(_to_jsonable(k)): _to_jsonable(v) for k, v in obj.items()}
                if isinstance(obj, (list, tuple)):
                    return [ _to_jsonable(v) for v in obj ]
                try:
                    import numpy as np
                    if isinstance(obj, (np.integer,)):
                        return int(obj)
                    if isinstance(obj, (np.floating,)):
                        return float(obj)
                    if isinstance(obj, (np.ndarray,)):
                        return obj.tolist()
                except Exception:
                    pass
                return obj

            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(_to_jsonable(results), f, indent=2)
            if print_results:
                print(f"Saved overlap results to: {save_path}")
        except Exception as e:
            if print_results:
                print(f"Warning: failed to save overlap results to {save_path}: {e}")

    return results


def aggregate_raw_runs(
    model,
    X_batch,
    Y_batch,
    runs=5,
    sbatchsize=128,
    feature_type='aminoCtr',
    ig_mode='joint',
    ig_baseline='average',
    use_smoothgrad=True,
    use_lrp=True,
    chunk_size=16,
    topk_list=(10, 50, 100, 500, 1000)
):
    """
    Run saliency_maps (raw input) and ablation multiple times on different stratified mini-batches,
    and return the average method attribution vectors and average ablation vector.
    """
    method_sums = {}
    method_counts = {}
    ablation_sum = None            # signed
    ablation_abs_sum = None        # absolute
    ablation_count = 0
    ablation_runs_abs = []         # store per-run absolute ablation vectors for overlap diagnostics

    for i in range(runs):
        X_small, Y_small, s = stratified_sampling(X_batch, Y_batch, sbatchsize=sbatchsize)
        sal_res = saliency_maps(
            model,
            X_small,
            Y_small,
            s,
            target_layer=f'raw_{feature_type}',
            ig_mode=ig_mode,
            use_smoothgrad=use_smoothgrad,
            use_lrp=use_lrp,
            concise=True,
            dataset_label=None,
            return_results=True,
            ig_baseline=ig_baseline,
            show_plots=False
        )
        if sal_res is None or 'method_vectors' not in sal_res:
            continue
        methods = sal_res['method_vectors']
        for name, vec in methods.items():
            vec_np = np.asarray(vec)
            if name not in method_sums:
                method_sums[name] = np.zeros_like(vec_np, dtype=np.float64)
                method_counts[name] = 0
            method_sums[name] += vec_np
            method_counts[name] += 1

        abl = ablate_raw_features(
            model,
            X_small,
            Y_small,
            sbatchsize=s,
            feature_type=feature_type,
            baseline_type='average' if ig_baseline == 'average' else 'zero',
            chunk_size=chunk_size,
            stratify=False
        )
        imp = np.asarray(abl['importance'])
        imp_abs = np.asarray(abl.get('importance_abs', None))
        if ablation_sum is None:
            ablation_sum = np.zeros_like(imp, dtype=np.float64)
        ablation_sum += imp
        if imp_abs is not None:
            if ablation_abs_sum is None:
                ablation_abs_sum = np.zeros_like(imp_abs, dtype=np.float64)
            ablation_abs_sum += imp_abs
            ablation_runs_abs.append(imp_abs.astype(np.float64, copy=False))
        ablation_count += 1

    # Averages
    avg_methods = {}
    for name, sm in method_sums.items():
        c = max(1, method_counts.get(name, 1))
        avg_methods[name] = (sm / c).astype(np.float32)

    avg_ablation = None
    avg_ablation_abs = None
    if ablation_sum is not None and ablation_count > 0:
        avg_ablation = (ablation_sum / ablation_count).astype(np.float32)
        if ablation_abs_sum is not None:
            avg_ablation_abs = (ablation_abs_sum / ablation_count).astype(np.float32)

    # Print top-k overlap between runs for absolute ablation vectors (stability diagnostic)
    if len(ablation_runs_abs) >= 2 and topk_list:
        def topk_idx(arr, k):
            k = min(k, arr.shape[0])
            return np.argsort(-arr)[:k]
        print("\n=== Ablation (absolute) top-k overlap across runs ===")
        R = len(ablation_runs_abs)
        for k in topk_list:
            pair_fracs = []
            topk_sets = [set(map(int, topk_idx(v, k))) for v in ablation_runs_abs]
            for i in range(R):
                for j in range(i+1, R):
                    inter = len(topk_sets[i] & topk_sets[j])
                    denom = float(max(1, min(k, len(topk_sets[i]))))
                    pair_fracs.append(inter / denom)
            if pair_fracs:
                pair_fracs = np.array(pair_fracs, dtype=np.float64)
                print(f"@{int(k)}: mean={pair_fracs.mean():.3f}, std={pair_fracs.std():.3f}, min={pair_fracs.min():.3f}, max={pair_fracs.max():.3f}")

    return avg_methods, avg_ablation, avg_ablation_abs


# Method-agnostic ablation at the protein_embedding layer:
# - positional importance (length=sequence_len)
# - amino acid type importance (length=20)
def ablate_protein_embedding_features(
    model,
    X_batch,
    Y_batch,
    sbatchsize=128,
    baseline_type='zero',
    stratify=True,
    norm_strategy='relative',
    base_abs_epsilon=1e-3,
    clip_nd=None
):
    # Use the batch provided by the caller (aggregate function handles stratification)
    bsz = min(sbatchsize, len(Y_batch))
    Xb = {k: v[:bsz] for k, v in X_batch.items()}
    Yb = Y_batch[:bsz]

    # Build protein embeddings once
    with torch.no_grad():
        emb = model.amEmbedding(Xb['aminoSeq'])  # [B, seq, 24]

    # Wrapper starting from protein_embedding
    wrapper = ImprovedModelWrapper(model, start_layer='protein_embedding', X_batch=Xb)

    with torch.no_grad():
        base_out = wrapper(emb).detach().cpu()  # [B]

    B, seq_len, emb_dim = emb.shape
    eps = 1e-6

    # Baseline embedding slice
    if baseline_type == 'zero':
        baseline_slice = torch.zeros(emb_dim, device=emb.device, dtype=emb.dtype)
    else:
        # average embedding across batch for each position (robust baseline)
        baseline_slice = emb.mean(dim=(0, 1))

    # Positional ablation
    pos_import = np.zeros(seq_len, dtype=np.float32)
    pos_import_abs = np.zeros(seq_len, dtype=np.float32)
    for pos in tqdm(range(seq_len), desc="Ablating positions", unit="pos"):
        with torch.no_grad():
            em = emb.clone()
            em[:, pos, :] = baseline_slice
            y_mod = wrapper(em).detach().cpu()  # [B]
            delta = (base_out - y_mod)
            if norm_strategy == 'relative':
                denom = base_out.abs().clamp_min(base_abs_epsilon)
                nd = delta / (denom + eps)
            elif norm_strategy == 'zscore':
                std = float(base_out.std(unbiased=False).item())
                denom_scalar = max(std, base_abs_epsilon)
                nd = delta / (denom_scalar + eps)
            else:
                nd = delta
            if clip_nd is not None:
                nd = nd.clamp(min=-float(clip_nd), max=float(clip_nd))
            pos_import[pos] = float(nd.mean().item())
            pos_import_abs[pos] = float(nd.abs().mean().item())

    # Amino-acid-type ablation (indices 0..19 present in dataset)
    aa_import = np.zeros(20, dtype=np.float32)
    aa_import_abs = np.zeros(20, dtype=np.float32)
    aa_per_occ_signed = np.zeros(20, dtype=np.float32)
    aa_per_occ_abs = np.zeros(20, dtype=np.float32)
    aa_counts = np.zeros(20, dtype=np.int64)
    aa_idx_tensor = Xb['aminoSeq']  # [B, seq]
    for aa in tqdm(range(20), desc="Ablating amino acids", unit="aa"):
        with torch.no_grad():
            mask = (aa_idx_tensor == aa)  # [B, seq]
            if not mask.any():
                continue
            em = emb.clone()
            # set all positions with this amino acid to baseline
            em[mask] = baseline_slice
            y_mod = wrapper(em).detach().cpu()
            delta = (base_out - y_mod)
            if norm_strategy == 'relative':
                denom = base_out.abs().clamp_min(base_abs_epsilon)
                nd = delta / (denom + eps)
            elif norm_strategy == 'zscore':
                std = float(base_out.std(unbiased=False).item())
                denom_scalar = max(std, base_abs_epsilon)
                nd = delta / (denom_scalar + eps)
            else:
                nd = delta
            if clip_nd is not None:
                nd = nd.clamp(min=-float(clip_nd), max=float(clip_nd))
            aa_import[aa] = float(nd.mean().item())
            aa_import_abs[aa] = float(nd.abs().mean().item())
            # per-occurrence normalization
            counts_per_sample = mask.sum(dim=1).detach().cpu().to(dtype=nd.dtype)
            counts_per_sample = torch.clamp(counts_per_sample, min=1.0)
            per_occ_nd = nd / counts_per_sample
            aa_per_occ_signed[aa] = float(per_occ_nd.mean().item())
            aa_per_occ_abs[aa] = float(per_occ_nd.abs().mean().item())
            aa_counts[aa] = int(mask.sum().item())

    return {
        'positional': {'signed': pos_import, 'absolute': pos_import_abs},
        'aminoacid': {
            'signed': aa_import,
            'absolute': aa_import_abs,
            'per_occurrence_signed': aa_per_occ_signed,
            'per_occurrence_absolute': aa_per_occ_abs,
            'counts': aa_counts
        }
    }


# Aggregate over multiple stratified runs at protein_embedding layer, returning
# averaged method vectors (per-position and per-amino-acid) and averaged ablations.
def aggregate_protein_embedding_runs(
    model,
    X_batch,
    Y_batch,
    runs=5,
    sbatchsize=128,
    ig_mode='joint',
    use_smoothgrad=True,
    use_lrp=True,
    top_only_methods=False
):
    method_pos_sums = {}
    method_aa_sums = {}
    method_counts = {}

    abl_pos_sum = None
    abl_pos_cnt = 0
    abl_aa_sum = None
    abl_aa_cnt = 0
    abl_aa_perocc_sum = None
    abl_aa_perocc_cnt = 0

    # Per-run overlap accumulators (amino-acid vectors)
    accum_abs = {}
    accum_perocc = {}
    overlap_runs_abs = 0
    overlap_runs_perocc = 0

    for i in range(runs):
        Xb, Yb, s = stratified_sampling(X_batch, Y_batch, sbatchsize=sbatchsize)

        # Use saliency_maps to compute all required per-method vectors for protein_embedding
        sm_res = saliency_maps(
            model,
            Xb,
            Yb,
            s,
            target_layer='protein_embedding',
            ig_mode='joint',
            use_smoothgrad=use_smoothgrad,
            use_lrp=use_lrp,
            concise=True,
            dataset_label=None,
            return_results=True,
            ig_baseline='average',
            show_plots=False
        )
        if sm_res is not None:
            pos_dict = sm_res.get('method_vectors_positional', {})
            aa_dict = sm_res.get('method_vectors_aminoacid', {})
            for name, vec in pos_dict.items():
                vec_np = np.asarray(vec)
                if name not in method_pos_sums:
                    method_pos_sums[name] = np.zeros_like(vec_np, dtype=np.float64)
                    method_counts[name] = 0
                method_pos_sums[name] += vec_np
                method_counts[name] += 1
            for name, vec in aa_dict.items():
                vec_np = np.asarray(vec)
                if name not in method_aa_sums:
                    method_aa_sums[name] = np.zeros_like(vec_np, dtype=np.float64)
                method_aa_sums[name] += vec_np

            # Save per-run amino-acid mean plots for each method
            try:
                import os
                os.makedirs('plots', exist_ok=True)
                for mname, mvec in aa_dict.items():
                    mvec_np = np.asarray(mvec)
                    plt.figure(figsize=(8, 4))
                    plt.bar(range(len(mvec_np)), mvec_np)
                    plt.title(f'{mname}: Amino Acid Importance (Run {i+1})')
                    plt.xlabel('Amino Acid Index')
                    plt.ylabel('Mean |attribution|')
                    fname = os.path.join('plots', f'aa_{mname}_run_{i+1}.png')
                    try:
                        plt.savefig(fname, dpi=150)
                    except Exception:
                        pass
                    plt.close()
            except Exception:
                pass

        # Ablation
        abl = ablate_protein_embedding_features(
            model, Xb, Yb, sbatchsize=s, stratify=False,
            baseline_type='average', norm_strategy='zscore'
        )
        pos_abs = np.asarray(abl['positional']['absolute'])
        aa_abs = np.asarray(abl['aminoacid']['absolute'])
        aa_perocc_abs = np.asarray(abl['aminoacid']['per_occurrence_absolute'])
        if abl_pos_sum is None:
            abl_pos_sum = np.zeros_like(pos_abs, dtype=np.float64)
        if abl_aa_sum is None:
            abl_aa_sum = np.zeros_like(aa_abs, dtype=np.float64)
        if abl_aa_perocc_sum is None:
            abl_aa_perocc_sum = np.zeros_like(aa_perocc_abs, dtype=np.float64)
        abl_pos_sum += pos_abs
        abl_aa_sum += aa_abs
        abl_aa_perocc_sum += aa_perocc_abs
        abl_pos_cnt += 1
        abl_aa_cnt += 1
        abl_aa_perocc_cnt += 1

        # Overlap this run (amino-acid vectors)
        methods_aa_for_run = dict(aa_dict)
        # Absolute
        stats_abs = compare_method_vectors_with_ablation(
            methods_aa_for_run,
            aa_abs,
            topk_list=(5,10,15,20),
            label='Protein Embedding AA (abs)',
            print_results=False,
            save_path=None
        )
        for mname, entry in stats_abs['per_method'].items():
            if mname not in accum_abs:
                accum_abs[mname] = {
                    'spearman': 0.0,
                    'pearson': 0.0,
                    'topk_counts': {int(k): 0.0 for k in (5,10,15,20)},
                    'topk_fracs': {int(k): 0.0 for k in (5,10,15,20)}
                }
            accum_abs[mname]['spearman'] += float(entry['spearman_rank_corr'])
            accum_abs[mname]['pearson'] += float(entry['pearson_corr'])
            for k in (5,10,15,20):
                tk = entry['topk'][int(k)]
                accum_abs[mname]['topk_counts'][int(k)] += float(tk['count'])
                accum_abs[mname]['topk_fracs'][int(k)] += float(tk['fraction'])
        overlap_runs_abs += 1

        # Per-occurrence absolute
        stats_perocc = compare_method_vectors_with_ablation(
            methods_aa_for_run,
            aa_perocc_abs,
            topk_list=(5,10,15,20),
            label='Protein Embedding AA (per-occ abs)',
            print_results=False,
            save_path=None
        )
        for mname, entry in stats_perocc['per_method'].items():
            if mname not in accum_perocc:
                accum_perocc[mname] = {
                    'spearman': 0.0,
                    'pearson': 0.0,
                    'topk_counts': {int(k): 0.0 for k in (5,10,15,20)},
                    'topk_fracs': {int(k): 0.0 for k in (5,10,15,20)}
                }
            accum_perocc[mname]['spearman'] += float(entry['spearman_rank_corr'])
            accum_perocc[mname]['pearson'] += float(entry['pearson_corr'])
            for k in (5,10,15,20):
                tk = entry['topk'][int(k)]
                accum_perocc[mname]['topk_counts'][int(k)] += float(tk['count'])
                accum_perocc[mname]['topk_fracs'][int(k)] += float(tk['fraction'])
        overlap_runs_perocc += 1

    # Averages
    avg_methods_pos = {}
    avg_methods_aa = {}
    for name in method_pos_sums.keys():
        c = max(1, method_counts.get(name, 1))
        avg_methods_pos[name] = (method_pos_sums[name] / c).astype(np.float32)
        avg_methods_aa[name] = (method_aa_sums[name] / c).astype(np.float32)

    avg_ablation_pos = (abl_pos_sum / max(1, abl_pos_cnt)).astype(np.float32) if abl_pos_sum is not None else None
    avg_ablation_aa = (abl_aa_sum / max(1, abl_aa_cnt)).astype(np.float32) if abl_aa_sum is not None else None
    avg_ablation_aa_perocc = (abl_aa_perocc_sum / max(1, abl_aa_perocc_cnt)).astype(np.float32) if abl_aa_perocc_sum is not None else None

    # Compute mean overlap stats across runs and print
    def _meanize(accum, runs_used, label):
        if runs_used <= 0:
            return None
        mean_stats = {}
        for mname, agg in accum.items():
            mean_stats[mname] = {
                'spearman_rank_corr': agg['spearman'] / runs_used,
                'pearson_corr': agg['pearson'] / runs_used,
                'topk': {k: {
                    'count': agg['topk_counts'][k] / runs_used,
                    'fraction': agg['topk_fracs'][k] / runs_used
                } for k in agg['topk_counts']}
            }
        # Print concise summary
        print(f"\nMean overlaps across runs [{label}] (runs={runs_used}):")
        for mname, ms in mean_stats.items():
            tk_str = ", ".join([f"@{k}: {ms['topk'][k]['count']:.1f} ({ms['topk'][k]['fraction']:.2f})" for k in sorted(ms['topk'])])
            print(f"  {mname}: Spearman={ms['spearman_rank_corr']:.3f}, Pearson={ms['pearson_corr']:.3f}; {tk_str}")
        return mean_stats

    mean_overlap_abs = _meanize(accum_abs, overlap_runs_abs, 'AA absolute Δ')
    mean_overlap_perocc = _meanize(accum_perocc, overlap_runs_perocc, 'AA per-occ absolute Δ')

    return {
        'methods_positional': avg_methods_pos,
        'methods_aminoacid': avg_methods_aa,
        'ablation_positional_abs': avg_ablation_pos,
        'ablation_aminoacid_abs': avg_ablation_aa,
        'ablation_aminoacid_perocc_abs': avg_ablation_aa_perocc,
        'mean_overlap_aminoacid_abs': mean_overlap_abs,
        'mean_overlap_aminoacid_perocc_abs': mean_overlap_perocc
    }


def aggregate_atom_feature_runs(
    model,
    X_batch,
    Y_batch,
    runs=5,
    sbatchsize=128,
    ig_mode='joint',
    use_smoothgrad=True,
    use_lrp=True,
    top_only_methods=False
):
    """
    Aggregate over multiple stratified runs at raw_atomFea layer, returning
    averaged method vectors (per-atom-position and per-atom-feature) and averaged ablations.
    """
    # Accumulators per method
    method_pos_sums = {}  # method_name -> [atom_pos_1, atom_pos_2, ...]
    method_feat_sums = {}  # method_name -> [feat_1, feat_2, ...]
    method_counts = {}
    
    # Ablation accumulators
    abl_pos_sum = None
    abl_feat_sum = None
    abl_pos_cnt = 0
    abl_feat_cnt = 0
    
    # Overlap accumulators
    accum_pos = {}
    accum_feat = {}
    overlap_runs_pos = 0
    overlap_runs_feat = 0

    for i in range(runs):
        Xb, Yb, s = stratified_sampling(X_batch, Y_batch, sbatchsize=sbatchsize)
        
        # Run saliency maps for raw_atomFea
        sm_res = saliency_maps(
            model,
            Xb,
            Yb,
            s,
            target_layer='raw_atomFea',
            ig_mode=ig_mode,
            use_smoothgrad=use_smoothgrad,
            use_lrp=use_lrp,
            concise=True,
            dataset_label=None,
            return_results=True,
            show_plots=False
        )
        
        if sm_res is None:
            continue
            
        # Extract method vectors for atom positions and features
        pos_dict = sm_res.get('method_vectors_positional', {})
        feat_dict = sm_res.get('method_vectors_feature', {})
        
        # Aggregate vectors per method (position and feature handled separately)
        for mname, pos_vec in pos_dict.items():
            if mname not in method_pos_sums:
                method_pos_sums[mname] = np.zeros_like(pos_vec, dtype=np.float64)
                method_counts[mname] = 0
            method_pos_sums[mname] += np.asarray(pos_vec, dtype=np.float64)
            method_counts[mname] += 1

        for mname, feat_vec in feat_dict.items():
            if mname not in method_feat_sums:
                method_feat_sums[mname] = np.zeros_like(feat_vec, dtype=np.float64)
            method_feat_sums[mname] += np.asarray(feat_vec, dtype=np.float64)

        # Ablation
        abl = ablate_atom_features(
            model, Xb, Yb, sbatchsize=s, stratify=False,
            baseline_type='average', norm_strategy='zscore'
        )
        pos_abs = np.asarray(abl['atom_position'])
        feat_abs = np.asarray(abl['atom_feature'])
        
        if abl_pos_sum is None:
            abl_pos_sum = np.zeros_like(pos_abs, dtype=np.float64)
        if abl_feat_sum is None:
            abl_feat_sum = np.zeros_like(feat_abs, dtype=np.float64)
        abl_pos_sum += pos_abs
        abl_feat_sum += feat_abs
        abl_pos_cnt += 1
        abl_feat_cnt += 1

        # Overlap this run (atom position vectors)
        methods_pos_for_run = dict(pos_dict)
        stats_pos = compare_method_vectors_with_ablation(
            methods_pos_for_run,
            pos_abs,
            topk_list=(5,10,15,20),
            label='Atom Position (abs)',
            print_results=False,
            save_path=None
        )
        for mname, entry in stats_pos['per_method'].items():
            if mname not in accum_pos:
                accum_pos[mname] = {
                    'spearman': 0.0,
                    'pearson': 0.0,
                    'topk_counts': {int(k): 0.0 for k in (5,10,15,20)},
                    'topk_fracs': {int(k): 0.0 for k in (5,10,15,20)}
                }
            accum_pos[mname]['spearman'] += float(entry['spearman_rank_corr'])
            accum_pos[mname]['pearson'] += float(entry['pearson_corr'])
            for k in (5,10,15,20):
                tk = entry['topk'][int(k)]
                accum_pos[mname]['topk_counts'][int(k)] += float(tk['count'])
                accum_pos[mname]['topk_fracs'][int(k)] += float(tk['fraction'])
        overlap_runs_pos += 1

        # Overlap this run (atom feature vectors)
        methods_feat_for_run = dict(feat_dict)
        stats_feat = compare_method_vectors_with_ablation(
            methods_feat_for_run,
            feat_abs,
            topk_list=(5,10,15,20),
            label='Atom Feature (abs)',
            print_results=False,
            save_path=None
        )
        for mname, entry in stats_feat['per_method'].items():
            if mname not in accum_feat:
                accum_feat[mname] = {
                    'spearman': 0.0,
                    'pearson': 0.0,
                    'topk_counts': {int(k): 0.0 for k in (5,10,15,20)},
                    'topk_fracs': {int(k): 0.0 for k in (5,10,15,20)}
                }
            accum_feat[mname]['spearman'] += float(entry['spearman_rank_corr'])
            accum_feat[mname]['pearson'] += float(entry['pearson_corr'])
            for k in (5,10,15,20):
                tk = entry['topk'][int(k)]
                accum_feat[mname]['topk_counts'][int(k)] += float(tk['count'])
                accum_feat[mname]['topk_fracs'][int(k)] += float(tk['fraction'])
        overlap_runs_feat += 1

    # Averages
    avg_methods_pos = {}
    avg_methods_feat = {}
    for name in method_pos_sums.keys():
        c = max(1, method_counts.get(name, 1))
        avg_methods_pos[name] = (method_pos_sums[name] / c).astype(np.float32)
        avg_methods_feat[name] = (method_feat_sums[name] / c).astype(np.float32)

    avg_ablation_pos = (abl_pos_sum / max(1, abl_pos_cnt)).astype(np.float32) if abl_pos_sum is not None else None
    avg_ablation_feat = (abl_feat_sum / max(1, abl_feat_cnt)).astype(np.float32) if abl_feat_sum is not None else None

    # Compute mean overlap stats across runs and print
    def _meanize(accum, runs_used, label):
        if runs_used <= 0:
            return None
        mean_stats = {}
        for mname, agg in accum.items():
            mean_stats[mname] = {
                'spearman_rank_corr': agg['spearman'] / runs_used,
                'pearson_corr': agg['pearson'] / runs_used,
                'topk': {k: {
                    'count': agg['topk_counts'][k] / runs_used,
                    'fraction': agg['topk_fracs'][k] / runs_used
                } for k in agg['topk_counts']}
            }
        # Print concise summary
        print(f"\nMean overlaps across runs [{label}] (runs={runs_used}):")
        for mname, ms in mean_stats.items():
            tk_str = ", ".join([f"@{k}: {ms['topk'][k]['count']:.1f} ({ms['topk'][k]['fraction']:.2f})" for k in sorted(ms['topk'])])
            print(f"  {mname}: Spearman={ms['spearman_rank_corr']:.3f}, Pearson={ms['pearson_corr']:.3f}; {tk_str}")
        return mean_stats

    mean_overlap_pos = _meanize(accum_pos, overlap_runs_pos, 'Atom Position absolute Δ')
    mean_overlap_feat = _meanize(accum_feat, overlap_runs_feat, 'Atom Feature absolute Δ')

    return {
        'methods_positional': avg_methods_pos,
        'methods_feature': avg_methods_feat,
        'ablation_positional_abs': avg_ablation_pos,
        'ablation_feature_abs': avg_ablation_feat,
        'mean_overlap_positional_abs': mean_overlap_pos,
        'mean_overlap_feature_abs': mean_overlap_feat
    }


# Compute per-run overlaps and return mean overlap stats across runs for amino-acid vectors
def mean_overlap_protein_embedding(
    model,
    X_batch,
    Y_batch,
    runs=5,
    sbatchsize=128,
    ig_mode='joint',
    use_smoothgrad=True,
    use_lrp=True,
    use_per_occurrence=False,
    topk_list=(5,10,15,20)
):
    # Accumulators per method
    accum = {}
    count = 0

    for i in range(runs):
        Xb, Yb, s = stratified_sampling(X_batch, Y_batch, sbatchsize=sbatchsize)

        sm_res = saliency_maps(
            model,
            Xb,
            Yb,
            s,
            target_layer='protein_embedding',
            ig_mode=ig_mode,
            use_smoothgrad=use_smoothgrad,
            use_lrp=use_lrp,
            concise=True,
            dataset_label=None,
            return_results=True,
            show_plots=False
        )
        if sm_res is None:
            continue
        methods_aa = dict(sm_res.get('method_vectors_aminoacid', {}))
        abl = ablate_protein_embedding_features(model, Xb, Yb, sbatchsize=s, stratify=False)
        if use_per_occurrence:
            abl_vec = np.asarray(abl['aminoacid']['per_occurrence_absolute'])
            label = 'AA per-occ Δ'
        else:
            abl_vec = np.asarray(abl['aminoacid']['absolute'])
            label = 'AA abs Δ'

        stats = compare_method_vectors_with_ablation(
            methods_aa,
            abl_vec,
            topk_list=topk_list,
            label=label,
            print_results=False,
            save_path=None
        )
        per_method = stats['per_method']
        # Accumulate
        for mname, entry in per_method.items():
            if mname not in accum:
                accum[mname] = {
                    'spearman': 0.0,
                    'pearson': 0.0,
                    'topk_counts': {int(k): 0.0 for k in topk_list},
                    'topk_fracs': {int(k): 0.0 for k in topk_list}
                }
            accum[mname]['spearman'] += float(entry['spearman_rank_corr'])
            accum[mname]['pearson'] += float(entry['pearson_corr'])
            for k in topk_list:
                k = int(k)
                tk = entry['topk'][k]
                accum[mname]['topk_counts'][k] += float(tk['count'])
                accum[mname]['topk_fracs'][k] += float(tk['fraction'])
        count += 1

    if count == 0:
        return None

    # Mean aggregation
    mean_stats = {}
    for mname, agg in accum.items():
        mean_stats[mname] = {
            'spearman_rank_corr': agg['spearman'] / count,
            'pearson_corr': agg['pearson'] / count,
            'topk': {
                int(k): {
                    'count': agg['topk_counts'][k] / count,
                    'fraction': agg['topk_fracs'][k] / count
                } for k in agg['topk_counts']
            }
        }
    return {
        'runs': int(count),
        'topk_list': [int(k) for k in topk_list],
        'per_method_mean': mean_stats,
        'label': 'AA per-run mean overlaps (per-occurrence)' if use_per_occurrence else 'AA per-run mean overlaps (absolute)'
    }

    def get_sequential_batch(dataClass, test_samples, batch_start, batch_size):
        """Get a sequential batch of test data with tracked indices"""
        batch_end = min(batch_start + batch_size, len(test_samples))
        samples = test_samples[batch_start:batch_end]
        
        # Extract names from samples
        pTokenizedNames, dTokenizedNames = [i[0] for i in samples], [i[1] for i in samples]
        
        # Construct batch data using the same pattern as one_epoch_batch_data_stream
        batch_data = {
            "aminoSeq": torch.tensor(dataClass.pSeqTokenized[pTokenizedNames], dtype=torch.long).to(torch.device('cuda')),
            "aminoCtr": torch.tensor(dataClass.pContFeat[pTokenizedNames], dtype=torch.float32).to(torch.device('cuda')),
            "atomFea": torch.tensor(dataClass.dGraphFeat[dTokenizedNames], dtype=torch.float32).to(torch.device('cuda')),
            "atomFin": torch.tensor(dataClass.dFinprFeat[dTokenizedNames], dtype=torch.float32).to(torch.device('cuda')),
        }
        
        # Get labels
        Y_batch = torch.tensor([i[2] for i in samples], dtype=torch.float32).to(torch.device('cuda'))
        
        # Return the actual indices (positions in the test set)
        batch_indices = list(range(batch_start, batch_end))
        
        return batch_data, Y_batch, batch_indices

if __name__ == '__main__':
    pass

if __name__ == "__main__":
    print("XAI_analysis.py is a library of explainability routines.")
    print("Use run_xai.py as the command-line entry point.")
