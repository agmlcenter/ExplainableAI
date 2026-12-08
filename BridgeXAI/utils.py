import warnings
warnings.filterwarnings("ignore")
import os
import pickle
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
# NOTE: 'import tensorflow as tf' was here but tf is never used anywhere in
# this file. It forced a multi-gigabyte dependency that can also fight with
# PyTorch over CUDA, so it has been removed.
import numpy as np
from progress import pbar as tqdm  # tqdm when installed, plain counter otherwise
import os,logging,random,torch
try:
    from deepchem.feat import graph_features
except Exception:
    graph_features = None
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit import DataStructs
from sklearn.feature_extraction.text import CountVectorizer
logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s', level=logging.INFO)
import sys
from sklearn.model_selection import train_test_split
from rdkit.Chem import AllChem


class DataClass:
    def __init__(self):
        pass

    def preprocess_gao(self, dataPath, pDataPath, pSeqMaxLen=1024, dSeqMaxLen=128, kmers=-1):
        # Open files and load data
        print('Loading the raw data...')

        # Initializations
        self.p2id,self.id2p = {},[] # Protein name to ID and ID to protein name mappings
        self.d2id,self.id2d = {},[] # Drug name to ID and ID to drug name mappings

        # Lists to store protein sequence, GO sequence, drug molecule, drug sequence, drug features, and drug fingerprints
        pSeqData,dMolData,dSeqData,dFeaData,dFinData = [],[],[],[],[]

        #protein and Drug counters
        pCnt,dCnt = 0,0

        # Dictionaries to store protein and drug names for each dataset split
        pNameData,dNameData = {'train':[],'valid':[],'test':[]},{'train':[],'valid':[],'test':[]}
        
        # Dictionaries to store edge sequences (interactions) and edge labels for each dataset split
        eSeqData,edgeLab = {},{}

        # Iterate through the dataset splits
        for sub in ['train','valid','test']:

            # Construct the path to the data files for the current split.
            path = os.path.join(dataPath,sub if sub!='valid' else 'dev')

            # Load protein amino acid vocabulary
            id2am = [i.strip() for i in open(os.path.join(path,'protein.vocab'),'r').readlines()]

            # Lists to store protein and drug names for the current split
            pnd,dnd = [],[]

            # Read protein data (name, sequence)
            for name,pSeq in zip(tqdm(open(os.path.join(path,'protein'),'r').readlines()),open(os.path.join(path,'protein.repr'),'r').readlines()):
                name,pSeq = 'p_'+name.strip(),pSeq.split()
                pnd.append(name)

                # If the protein is new, Assign an ID to the protein, Store the protein name by ID, and increment the protein counter
                if name not in self.p2id:
                    self.p2id[name] = pCnt
                    self.id2p.append(name)
                    pCnt += 1

                    pSeqData.append([id2am[int(i)] for i in pSeq]) # Convert amino acid indices to names

            for name,smi in zip(tqdm(open(os.path.join(path,'chem'),'r').readlines()),open(os.path.join(path,'chem.repr'),'r').readlines()): # Read drug data (name, SMILES)
                name,smi = 'd_'+name.strip(),smi.strip()
                dnd.append(name)

                # Exactly like proteins
                if name not in self.d2id:
                    self.d2id[name] = dCnt
                    self.id2d.append(name)
                    dCnt += 1

                    mol = Chem.MolFromSmiles(smi)
                    dMolData.append(mol)
                    dSeqData.append([a.GetSymbol() for a in mol.GetAtoms()])
                    # Use deepchem graph features when available; fallback to zeros
                    if graph_features is not None:
                        dFeaData.append([graph_features.atom_features(a) for a in mol.GetAtoms()])
                    else:
                        dFeaData.append([[0]*75 for _ in mol.GetAtoms()])

                    # Compute Morgan fingerprint and capture bitInfo (substructure tracing)
                    bitInfo_local = {}
                    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=1024, bitInfo=bitInfo_local)
                    # store fingerprint as numpy array
                    fp_np = np.zeros((1024,), dtype=np.int8)
                    DataStructs.ConvertToNumpyArray(fp, fp_np)
                    dFinData.append(fp_np)
                    # serialize bitInfo mapping for this molecule
                    # bitInfo: {bitId: [(atomIdx, radius), ...]}
                    if 'dFinprBitInfo' not in self.__dict__:
                        self.dFinprBitInfo = []
                    bitInfo_ser = {int(k): [[int(ai), int(r)] for (ai, r) in v] for k, v in bitInfo_local.items()}
                    self.dFinprBitInfo.append(bitInfo_ser)
                    
            # Read positive and negative edges (interactions)
            posEdge,negEdge = [i.strip().split(',')[1::2] for i in open(os.path.join(path,'edges.pos'),'r').readlines()],[i.strip().split(',')[1::2] for i in open(os.path.join(path,'edges.neg'),'r').readlines()]
            # Convert protein and drug names to IDs and create edge lists with labels
            posEdge,negEdge = [[self.p2id['p_'+p],self.d2id['d_'+d],1] for d,p in posEdge],[[self.p2id['p_'+p],self.d2id['d_'+d],0] for d,p in negEdge]
            # Store the edge data for the current split
            eSeqData[sub] = posEdge+negEdge

            # Initialize an edge label matrix
            edgeLab[sub] = -np.ones((pCnt,dCnt),dtype=np.int32)
            # Set labels for positive edges and negative edges
            edgeLab[sub][[i[0] for i in posEdge],[i[1] for i in posEdge]] = 1
            edgeLab[sub][[i[0] for i in negEdge],[i[1] for i in negEdge]] = 0

            # Find proteins and drugs with no interactions
            invalidP = set([self.id2p[i] for i in np.arange(len(self.id2p))[(edgeLab[sub]>-1).sum(axis=1)==0]])
            invalidD = set([self.id2d[i] for i in np.arange(len(self.id2d))[(edgeLab[sub]>-1).sum(axis=0)==0]])

            # Filter out invalid proteins and drugs
            pNameData[sub],dNameData[sub] = [i for i in pnd if i not in invalidP],[i for i in dnd if i not in invalidD]

        # Get the mapping variables
        print('Getting the mapping variables......')
        # Amino acid to ID and ID to amino acid mappings
        self.am2id,self.id2am = {"<UNK>":0,"<EOS>":1},["<UNK>","<EOS>"]
        # Initialize counters for amino acids
        amCnt = 2
        # Iterate through protein sequences
        for pSeq in pSeqData:
            for am in pSeq:
                if am not in self.am2id:
                    self.am2id[am] = amCnt
                    self.id2am.append(am)
                    amCnt += 1
        self.amNum = amCnt

        # Atom to ID and ID to atom mappings
        self.at2id,self.id2at = {"<UNK>":0,"<EOS>":1},["<UNK>","<EOS>"]
        atCnt = 2
        for dSeq in dSeqData:
            for at in dSeq:
                if at not in self.at2id:
                    self.at2id[at] = atCnt
                    self.id2at.append(at)
                    atCnt += 1
        self.atNum = atCnt

        # Tokenized protein data
        # Lists to store tokenized protein
        pSeqTokenized = []
        for pSeq in pSeqData:
            pSeq = [self.am2id[am] for am in pSeq]
            # Pad the protein sequence with EOS tokens (ID 1)
            pSeqTokenized.append( pSeq[:pSeqMaxLen] + [1]*max(pSeqMaxLen-len(pSeq),0) )

        # Storing results
        self.trainSampleNum,self.validSampleNum,self.testSampleNum = len(eSeqData['train']),len(eSeqData['valid']),len(eSeqData['test'])
        # Store the protein and drug names for each dataset split ('train', 'valid', 'test').
        self.pNameData,self.dNameData = pNameData,dNameData
        # Store the protein sequence data (amino acid names)
        self.pSeqData = pSeqData
        # Store the drug sequence data (atom symbols) and RDKit molecule objects.
        self.dSeqData,self.dMolData = dSeqData,dMolData
        # Convert tokenized protein sequences (amino acid IDs) and GO term sequences (GO term IDs) to NumPy arrays of integers.
        self.pSeqTokenized = np.array(pSeqTokenized,dtype=np.int32)

        # Initialize a CountVectorizer to create character n-gram features.  ngram_range=(1, 3) means it will consider 1-grams, 2-grams, and 3-grams.
        ctr = CountVectorizer(ngram_range=(1, 3), analyzer='char')
        # Fit the CountVectorizer on the protein sequences and transform them into a matrix of character n-gram counts. The result is converted to a NumPy array of floats.
        pContFeat = ctr.fit_transform([''.join(i) for i in self.pSeqData]).toarray().astype('float32')
        # Get the indices of the 1-gram, 2-gram, and 3-gram features.
        # Keep the k-mer vocabulary so aminoCtr column indices can be mapped back
        # to k-mer strings later; it is pickled together with the rest of the state.
        self.pContFeatNames = [str(i) for i in ctr.get_feature_names_out()]
        k1,k2,k3 = [len(i)==1 for i in ctr.get_feature_names_out()],[len(i)==2 for i in ctr.get_feature_names_out()],[len(i)==3 for i in ctr.get_feature_names_out()]
        
        # Normalize the n-gram features by subtracting the mean and dividing by the standard deviation for each protein. Adding a small epsilon (1e-8) prevents division by zero.
        pContFeat[:,k1] = (pContFeat[:,k1] - pContFeat[:,k1].mean(axis=1).reshape(-1,1))/(pContFeat[:,k1].std(axis=1).reshape(-1,1)+1e-8)
        pContFeat[:,k2] = (pContFeat[:,k2] - pContFeat[:,k2].mean(axis=1).reshape(-1,1))/(pContFeat[:,k2].std(axis=1).reshape(-1,1)+1e-8)
        pContFeat[:,k3] = (pContFeat[:,k3] - pContFeat[:,k3].mean(axis=1).reshape(-1,1))/(pContFeat[:,k3].std(axis=1).reshape(-1,1)+1e-8)

        # Normalize all features across all proteins.
        pContFeat = (pContFeat-pContFeat.mean(axis=0)) / (pContFeat.std(axis=0)+1e-8)
        # Store the protein character n-gram features.
        self.pContFeat = pContFeat

        # Pad the atom features with zeros to have a consistent length (dSeqMaxLen) and store them as a NumPy array.  75 is likely the number of features per atom.
        self.dGraphFeat = np.array([i+[[0]*75]*(dSeqMaxLen-len(i)) for i in dFeaData], dtype=np.int8)
        # Store the drug fingerprints as a NumPy array and parameters.
        self.dFinprFeat = np.array(dFinData, dtype=np.int8)
        self.fingerprint_params = {'type':'Morgan', 'radius':2, 'fpSize':1024}
        # Store the edge (interaction) data and labels for each dataset split.
        self.eSeqData,self.edgeLab = eSeqData,edgeLab
        self.vector = {}

        self.save_preprocessed(save_path=pDataPath)

    def save_preprocessed(self, save_path):
        os.makedirs(save_path, exist_ok=True)
        with open(os.path.join(save_path, 'preprocessed_gao_withbitinfo.pkl'), 'wb') as f:
            pickle.dump(self.__dict__, f)

    def load_preprocessed(self, load_path):
        with open(load_path, 'rb') as f:
            self.__dict__.update(pickle.load(f))

    def random_batch_data_stream(self, batchSize=32, type='train', device=torch.device('cpu')):

        edges = [i for i in self.eSeqData[type]]
        while True:
            random.shuffle(edges)
            for i in range((len(edges)+batchSize-1)//batchSize):
                samples = edges[i*batchSize:(i+1)*batchSize]
                pTokenizedNames,dTokenizedNames = [i[0] for i in samples],[i[1] for i in samples]

                yield {
                        "aminoSeq":torch.tensor(self.pSeqTokenized[pTokenizedNames], dtype=torch.long).to(device), \
                        "aminoCtr":torch.tensor(self.pContFeat[pTokenizedNames], dtype=torch.float32).to(device), \
                        "atomFea":torch.tensor(self.dGraphFeat[dTokenizedNames], dtype=torch.float32).to(device), \
                        "atomFin":torch.tensor(self.dFinprFeat[dTokenizedNames], dtype=torch.float32).to(device), \
                        }, torch.tensor([i[2] for i in samples], dtype=torch.float32).to(device)

    def one_epoch_batch_data_stream(self, batchSize=32, type='valid', device=torch.device('cpu')):

        edges = self.eSeqData[type]
        for i in range((len(edges)+batchSize-1)//batchSize):
            samples = edges[i*batchSize:(i+1)*batchSize]
            pTokenizedNames,dTokenizedNames = [i[0] for i in samples],[i[1] for i in samples]

            yield {
                    "aminoSeq":torch.tensor(self.pSeqTokenized[pTokenizedNames], dtype=torch.long).to(device), \
                    "aminoCtr":torch.tensor(self.pContFeat[pTokenizedNames], dtype=torch.float32).to(device), \
                    "atomFea":torch.tensor(self.dGraphFeat[dTokenizedNames], dtype=torch.float32).to(device), \
                    "atomFin":torch.tensor(self.dFinprFeat[dTokenizedNames], dtype=torch.float32).to(device), \
                    }, torch.tensor([i[2] for i in samples], dtype=torch.float32).to(device)

    def analyze_features(self):
        """
        Perform exploratory data analysis on the processed features.
        """
        print("\n=== Feature Analysis Report ===\n")
        
        # 1. Basic Dataset Statistics
        print("1. Dataset Size Statistics:")
        print(f"Number of proteins: {len(self.pSeqData)}")
        print(f"Number of drugs: {len(self.dSeqData)}")
        print(f"Number of interactions: {sum(len(edges) for edges in self.eSeqData.values())}")
        print(f"Train/Valid/Test split sizes: {len(self.eSeqData['train'])}/{len(self.eSeqData['valid'])}/{len(self.eSeqData['test'])}")
        
        # 2. Protein Sequence Analysis
        print("\n2. Protein Sequence Analysis:")
        p_seq_lengths = [len(seq) for seq in self.pSeqData]
        print(f"Protein sequence length statistics:")
        print(f"  Min length: {min(p_seq_lengths)}")
        print(f"  Max length: {max(p_seq_lengths)}")
        print(f"  Mean length: {sum(p_seq_lengths)/len(p_seq_lengths):.2f}")
        print(f"  Median length: {sorted(p_seq_lengths)[len(p_seq_lengths)//2]}")
        
        # Amino acid distribution
        aa_counts = {}
        for seq in self.pSeqData:
            for aa in seq:
                aa_counts[aa] = aa_counts.get(aa, 0) + 1
        
        print("\nTop 10 most common amino acids:")
        for aa, count in sorted(aa_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"  {aa}: {count} occurrences")
        
        # 3. Drug Analysis
        print("\n3. Drug Analysis:")
        d_seq_lengths = [len(seq) for seq in self.dSeqData]
        print(f"Drug sequence length statistics:")
        print(f"  Min length: {min(d_seq_lengths)}")
        print(f"  Max length: {max(d_seq_lengths)}")
        print(f"  Mean length: {sum(d_seq_lengths)/len(d_seq_lengths):.2f}")
        print(f"  Median length: {sorted(d_seq_lengths)[len(d_seq_lengths)//2]}")
        
        # Atom distribution
        atom_counts = {}
        for seq in self.dSeqData:
            for atom in seq:
                atom_counts[atom] = atom_counts.get(atom, 0) + 1
        
        print("\nTop 10 most common atoms:")
        for atom, count in sorted(atom_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"  {atom}: {count} occurrences")
        
        # 4. Feature Matrix Analysis
        print("\n4. Feature Matrix Analysis:")
        print("Protein character n-gram features (pContFeat):")
        print(f"  Shape: {self.pContFeat.shape}")
        print(f"  Sparsity: {(self.pContFeat == 0).sum() / self.pContFeat.size:.2%}")
        
        print("\nDrug graph features (dGraphFeat):")
        print(f"  Shape: {self.dGraphFeat.shape}")
        print(f"  Sparsity: {(self.dGraphFeat == 0).sum() / self.dGraphFeat.size:.2%}")
        
        print("\nDrug fingerprint features (dFinprFeat):")
        print(f"  Shape: {self.dFinprFeat.shape}")
        print(f"  Sparsity: {(self.dFinprFeat == 0).sum() / self.dFinprFeat.size:.2%}")
        
        # 5. Interaction Analysis
        print("\n5. Interaction Analysis:")
        train_interactions = self.edgeLab['train']
        valid_interactions = self.edgeLab['valid']
        test_interactions = self.edgeLab['test']
        
        print("Interaction distribution:")
        print(f"  Train positive interactions: {(train_interactions == 1).sum()}")
        print(f"  Train negative interactions: {(train_interactions == 0).sum()}")
        print(f"  Valid positive interactions: {(valid_interactions == 1).sum()}")
        print(f"  Valid negative interactions: {(valid_interactions == 0).sum()}")
        print(f"  Test positive interactions: {(test_interactions == 1).sum()}")
        print(f"  Test negative interactions: {(test_interactions == 0).sum()}")
        
        # 6. Vocabulary Analysis
        print("\n6. Vocabulary Analysis:")
        print(f"Number of unique amino acids: {len(self.am2id)}")
        print(f"Number of unique atoms: {len(self.at2id)}")
        print(f"Number of unique GO terms: {len(self.go2id)}")
        
        # 7. Memory Usage
        print("\n7. Memory Usage (approximate):")
        total_memory = 0
        for attr in ['pSeqData', 'dSeqData', 'pContFeat', 'dGraphFeat', 'dFinprFeat', 'dAdjMat']:
            if hasattr(self, attr):
                data = getattr(self, attr)
                if isinstance(data, np.ndarray):
                    memory = data.nbytes
                elif isinstance(data, list):
                    memory = sum(sys.getsizeof(x) for x in data)
                else:
                    memory = sys.getsizeof(data)
                total_memory += memory
                print(f"  {attr}: {memory/1024/1024:.2f} MB")
        
        print(f"\nTotal memory usage: {total_memory/1024/1024:.2f} MB")

    def handle_cold_start(self):
        """
        Handle cold-start setting by ensuring validation and test sets contain only unseen proteins and drugs.
        Removes edges from training that involve proteins or drugs that appear in validation or test sets.
        """
        print("Handling cold-start setting...")
        
        # Get the initial edges from the data
        if isinstance(self.eSeqData, dict):
            # For DataClass
            train_edges = np.array(self.eSeqData['train'])
            valid_edges = np.array(self.eSeqData['valid'])
            test_edges = np.array(self.eSeqData['test'])
        else:
            # For DataClass_normal
            train_edges = self.eSeqData[self.trainIdList]
            valid_edges = self.eSeqData[self.validIdList]
            test_edges = self.eSeqData[self.testIdList]
        
        print(f"\nInitial split sizes:")
        print(f"Train: {len(train_edges)}")
        print(f"Valid: {len(valid_edges)}")
        print(f"Test: {len(test_edges)}")
        
        # Get unique proteins and drugs from each split
        train_proteins = set(train_edges[:, 0])
        train_drugs = set(train_edges[:, 1])
        valid_proteins = set(valid_edges[:, 0])
        valid_drugs = set(valid_edges[:, 1])
        test_proteins = set(test_edges[:, 0])
        test_drugs = set(test_edges[:, 1])
        
        # Count internal duplications (proteins/drugs that appear multiple times within the same split)
        def count_internal_duplicates(edges):
            protein_counts = np.bincount(edges[:, 0])
            drug_counts = np.bincount(edges[:, 1])
            return (np.sum(protein_counts > 1), np.sum(drug_counts > 1))
        
        train_dup = count_internal_duplicates(train_edges)
        valid_dup = count_internal_duplicates(valid_edges)
        test_dup = count_internal_duplicates(test_edges)
        
        print("\nInternal duplication analysis (within each split):")
        print("\nTrain set:")
        print(f"Proteins: {len(train_proteins)} unique, {train_dup[0]} appear multiple times")
        print(f"Drugs: {len(train_drugs)} unique, {train_dup[1]} appear multiple times")
        
        print("\nValid set:")
        print(f"Proteins: {len(valid_proteins)} unique, {valid_dup[0]} appear multiple times")
        print(f"Drugs: {len(valid_drugs)} unique, {valid_dup[1]} appear multiple times")
        
        print("\nTest set:")
        print(f"Proteins: {len(test_proteins)} unique, {test_dup[0]} appear multiple times")
        print(f"Drugs: {len(test_drugs)} unique, {test_dup[1]} appear multiple times")
        
        print("\nCross-split duplication analysis:")
        print("\nProteins:")
        print(f"Train proteins: {len(train_proteins)}")
        print(f"  - Found in validation: {len(train_proteins & valid_proteins)}")
        print(f"  - Found in test: {len(train_proteins & test_proteins)}")
        print(f"  - Found in both valid and test: {len(train_proteins & valid_proteins & test_proteins)}")
        
        print(f"\nValid proteins: {len(valid_proteins)}")
        print(f"  - Found in train: {len(valid_proteins & train_proteins)}")
        print(f"  - Found in test: {len(valid_proteins & test_proteins)}")
        print(f"  - Found in both train and test: {len(valid_proteins & train_proteins & test_proteins)}")
        
        print(f"\nTest proteins: {len(test_proteins)}")
        print(f"  - Found in train: {len(test_proteins & train_proteins)}")
        print(f"  - Found in valid: {len(test_proteins & valid_proteins)}")
        print(f"  - Found in both train and valid: {len(test_proteins & train_proteins & valid_proteins)}")
        
        print("\nDrugs:")
        print(f"Train drugs: {len(train_drugs)}")
        print(f"  - Found in validation: {len(train_drugs & valid_drugs)}")
        print(f"  - Found in test: {len(train_drugs & test_drugs)}")
        print(f"  - Found in both valid and test: {len(train_drugs & valid_drugs & test_drugs)}")
        
        print(f"\nValid drugs: {len(valid_drugs)}")
        print(f"  - Found in train: {len(valid_drugs & train_drugs)}")
        print(f"  - Found in test: {len(valid_drugs & test_drugs)}")
        print(f"  - Found in both train and test: {len(valid_drugs & train_drugs & test_drugs)}")
        
        print(f"\nTest drugs: {len(test_drugs)}")
        print(f"  - Found in train: {len(test_drugs & train_drugs)}")
        print(f"  - Found in valid: {len(test_drugs & valid_drugs)}")
        print(f"  - Found in both train and valid: {len(test_drugs & train_drugs & valid_drugs)}")
        
        # Get unique proteins and drugs from validation and test sets
        valid_test_proteins = valid_proteins | test_proteins
        valid_test_drugs = valid_drugs | test_drugs
        
        print(f"\nProteins in validation/test: {len(valid_test_proteins)}")
        print(f"Drugs in validation/test: {len(valid_test_drugs)}")
        
        # Filter training edges to remove any that involve proteins or drugs from validation/test
        filtered_train_edges = []
        for edge in train_edges:
            p_idx, d_idx = edge[0], edge[1]
            if p_idx not in valid_test_proteins and d_idx not in valid_test_drugs:
                filtered_train_edges.append(edge)
        
        filtered_train_edges = np.array(filtered_train_edges)
        
        print(f"\nFinal split sizes:")
        print(f"Train: {len(filtered_train_edges)}")
        print(f"Valid: {len(valid_edges)}")
        print(f"Test: {len(test_edges)}")
        
        # Update class attributes
        if isinstance(self.eSeqData, dict):
            # For DataClass
            self.eSeqData = {
                'train': filtered_train_edges,
                'valid': valid_edges,
                'test': test_edges
            }
            self.trainSampleNum = len(filtered_train_edges)
            self.validSampleNum = len(valid_edges)
            self.testSampleNum = len(test_edges)
            
            # No need to modify feature matrices as they are indexed by protein/drug ID
            # The edges already contain the correct protein and drug IDs
            
        else:
            # For DataClass_normal
            # Create new indices that maintain the order of the original data
            new_train_indices = list(range(len(filtered_train_edges)))
            new_valid_indices = list(range(len(filtered_train_edges), len(filtered_train_edges) + len(valid_edges)))
            new_test_indices = list(range(len(filtered_train_edges) + len(valid_edges), 
                                        len(filtered_train_edges) + len(valid_edges) + len(test_edges)))
            
            # Update the indices
            self.trainIdList = new_train_indices
            self.validIdList = new_valid_indices
            self.testIdList = new_test_indices
            
            # Update sample counts
            self.trainSampleNum = len(filtered_train_edges)
            self.validSampleNum = len(valid_edges)
            self.testSampleNum = len(test_edges)
            
            # Update eSeqData to maintain the new order
            self.eSeqData = np.concatenate([filtered_train_edges, valid_edges, test_edges])

    def get_protein_indices(self, split='train'):
        """
        Get the protein indices for a given data split.
        
        Args:
            split (str): The data split to get protein indices for ('train', 'valid', or 'test')
            
        Returns:
            numpy.ndarray: Array of protein indices corresponding to each interaction in the split
        """
        if isinstance(self.eSeqData, dict):
            # For DataClass
            edges = np.array(self.eSeqData[split])
            return edges[:, 0]  # First column contains protein indices
        else:
            # For DataClass_normal
            if split == 'train':
                idList = self.trainIdList
            elif split == 'valid':
                idList = self.validIdList
            else:
                idList = self.testIdList
            edges = self.eSeqData[idList]
            return edges[:, 0]  # First column contains protein indices


class DataClass_normal:

    def __init__(self):
        pass

    def preprocess_human_elegans(self, dataPath, pDataPath, pSeqMaxLen=1024, dSeqMaxLen=128, kmers=-1, validSize=0.2, testSize=0.0, sep=' ', save_name=None, randomState=None):
        # Open files and load data
        print('Loading the raw data...')
        self.p2id,self.id2p = {},[]
        self.d2id,self.id2d = {},[]
        pCnt,dCnt = 0,0
        pSeqData,dMolData,dSeqData,dFeaData,dFinData = [],[],[],[],[]
        eSeqData = []

        atomFeaturizer = graph_features.WeaveFeaturizer() if graph_features is not None else None

        path = os.path.join(dataPath)
        with open(path, 'r') as f:
            while True:
                line = f.readline()
                if line=='':
                    break
                drug,protein,lab = line.strip().split(sep)
                
                if protein not in self.p2id:
                    pSeqData.append( protein )
                    self.p2id[protein] = pCnt
                    self.id2p.append(protein)
                    pCnt += 1
                if drug not in self.d2id:
                    mol = Chem.MolFromSmiles(drug)
                    if mol is None: continue
                    dSeqData.append( [a.GetSymbol() for a in mol.GetAtoms()] )
                    dMolData.append( mol )
                    # Use deepchem graph features when available; fallback to zeros
                    if graph_features is not None:
                        dFeaData.append( [graph_features.atom_features(a) for a in mol.GetAtoms()] )
                    else:
                        dFeaData.append( [[0]*75 for _ in mol.GetAtoms()] )

                    # Morgan fingerprint with bitInfo
                    bitInfo_local = {}
                    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=1024, bitInfo=bitInfo_local)
                    fp_np = np.zeros((1024,), dtype=np.int8)
                    DataStructs.ConvertToNumpyArray(fp, fp_np)
                    dFinData.append(fp_np)
                    if 'dFinprBitInfo' not in self.__dict__:
                        self.dFinprBitInfo = []
                    bitInfo_ser = {int(k): [[int(ai), int(r)] for (ai, r) in v] for k, v in bitInfo_local.items()}
                    self.dFinprBitInfo.append(bitInfo_ser)

                    self.d2id[drug] = dCnt
                    self.id2d.append(drug)
                    dCnt += 1

                eSeqData.append( [self.p2id[protein], self.d2id[drug], lab] )

        # Get the mapping variables
        print('Getting the mapping variables......')
        self.am2id,self.id2am = {"<UNK>":0,"<EOS>":1},["<UNK>","<EOS>"]
        amCnt = 2
        for pSeq in tqdm(pSeqData):
            for am in pSeq:
                if am not in self.am2id:
                    self.am2id[am] = amCnt
                    self.id2am.append(am)
                    amCnt += 1
        self.amNum = amCnt

        self.at2id,self.id2at = {"<UNK>":0,"<EOS>":1},["<UNK>","<EOS>"]
        atCnt = 2
        for dSeq in tqdm(dSeqData):
            for at in dSeq:
                if at not in self.at2id:
                    self.at2id[at] = atCnt
                    self.id2at.append(at)
                    atCnt += 1
        self.atNum = atCnt

        print('Tokenizing the data...')
        # Tokenized protein data
        pSeqTokenized = []
        pSeqLen = []
        for pSeq in tqdm(pSeqData):
            pSeq = [self.am2id[am] for am in pSeq]
            pSeqLen.append( min(len(pSeq),pSeqMaxLen) )
            pSeqTokenized.append( pSeq[:pSeqMaxLen] + [1]*max(pSeqMaxLen-len(pSeq),0) )

        # Tokenized drug data
        dSeqTokenized = []
        dSeqLen = []
        for dSeq in tqdm(dSeqData):
            atoms = [self.at2id[i] for i in dSeq]
            dSeqLen.append( min(len(dSeq),dSeqMaxLen) )
            dSeqTokenized.append( atoms[:dSeqMaxLen] + [1]*max(dSeqMaxLen-len(atoms),0) )

        # Finish
        print('Finished...')

        # testSize=0.0 reproduces the original two-way split: train + a single
        # held-out fold named 'valid', which is ALSO the fold used for early
        # stopping and checkpoint selection, so metrics on it are optimistic.
        # testSize>0 carves a third fold that is never seen during training or
        # model selection, and which should be used for all reported metrics.
        if testSize and testSize > 0:
            trainIds, restIds = train_test_split(
                range(len(eSeqData)), test_size=validSize + testSize,
                random_state=randomState)
            validIds, testIds = train_test_split(
                restIds, test_size=testSize / (validSize + testSize),
                random_state=randomState)
            self.trainIdList, self.validIdList, self.testIdList = trainIds, validIds, testIds
            print(f'Three-way split: train {len(trainIds)} / valid {len(validIds)} '
                  f'/ test {len(testIds)}. Early stopping uses valid; report test.')
        else:
            self.trainIdList,self.validIdList = train_test_split(
                range(len(eSeqData)), test_size=validSize, random_state=randomState)
            self.testIdList = []
            print(f'Two-way split: train {len(self.trainIdList)} / valid '
                  f'{len(self.validIdList)}. NOTE: the valid fold is used for early '
                  f'stopping, so metrics on it are not held out.')
        self.trainSampleNum,self.validSampleNum,self.testSampleNum = len(self.trainIdList),len(self.validIdList),len(self.testIdList)

        self.pSeqMaxLen,self.dSeqMaxLen = pSeqMaxLen,dSeqMaxLen
        self.pSeqData = pSeqData
        self.dSeqData,self.dMolData = dSeqData,dMolData
        self.pSeqLen,self.dSeqLen = np.array(pSeqLen, dtype=np.int32),np.array(dSeqLen, dtype=np.int32)
        self.pSeqTokenized = np.array(pSeqTokenized,dtype=np.int32)

        ctr = CountVectorizer(ngram_range=(1, 3), analyzer='char')
        pContFeat = ctr.fit_transform([''.join(i) for i in self.pSeqData]).toarray().astype('float32')
        # Keep the k-mer vocabulary so aminoCtr column indices can be mapped back
        # to k-mer strings later; it is pickled together with the rest of the state.
        self.pContFeatNames = [str(i) for i in ctr.get_feature_names_out()]
        k1,k2,k3 = [len(i)==1 for i in ctr.get_feature_names_out()],[len(i)==2 for i in ctr.get_feature_names_out()],[len(i)==3 for i in ctr.get_feature_names_out()]
        
        pContFeat[:,k1] = (pContFeat[:,k1] - pContFeat[:,k1].mean(axis=1).reshape(-1,1))/(pContFeat[:,k1].std(axis=1).reshape(-1,1)+1e-8)
        pContFeat[:,k2] = (pContFeat[:,k2] - pContFeat[:,k2].mean(axis=1).reshape(-1,1))/(pContFeat[:,k2].std(axis=1).reshape(-1,1)+1e-8)
        pContFeat[:,k3] = (pContFeat[:,k3] - pContFeat[:,k3].mean(axis=1).reshape(-1,1))/(pContFeat[:,k3].std(axis=1).reshape(-1,1)+1e-8)
        mean,std = pContFeat.mean(axis=0),pContFeat.std(axis=0)+1e-8
        pContFeat = (pContFeat-mean) / std
        self.pContFeatVectorizer = {'transformer':ctr, 'mean':mean, 'std':std}
        self.pContFeat = pContFeat

        self.dSeqTokenized = np.array(dSeqTokenized,dtype=np.int32)
        self.dGraphFeat = np.array([i[:dSeqMaxLen]+[[0]*75]*(dSeqMaxLen-len(i)) for i in dFeaData], dtype=np.int8)
        self.dFinprFeat = np.array(dFinData, dtype=np.int8)
        self.fingerprint_params = {'type':'Morgan', 'radius':2, 'fpSize':1024}
        self.eSeqData = np.array(eSeqData, dtype=np.int32)
        self.vector = {}

        if save_name is None:
            save_name = 'preprocessed_celegans_withbitinfo.pkl'
        self.save_preprocessed(save_path=pDataPath, filename=save_name)

    def save_preprocessed(self, save_path, filename='preprocessed_celegans_withbitinfo.pkl'):
        os.makedirs(save_path, exist_ok=True)
        with open(os.path.join(save_path, filename), 'wb') as f:
            pickle.dump(self.__dict__, f)

    def load_preprocessed(self, load_path):
        with open(load_path, 'rb') as f:
            self.__dict__.update(pickle.load(f))

    def random_batch_data_stream(self, batchSize=32, type='train', device=torch.device('cpu')):
        if type=='train':
            idList = list(self.trainIdList)
        elif type=='valid':
            idList = list(self.validIdList)
        else:
            idList = list(self.testIdList)
        while True:
            random.shuffle(idList)
            for i in range((len(idList)+batchSize-1)//batchSize):
                samples = idList[i*batchSize:(i+1)*batchSize]
                edges = self.eSeqData[samples]
                pTokenizedNames,dTokenizedNames = [i[0] for i in edges],[i[1] for i in edges]
                yield {
                        "aminoSeq":torch.tensor(self.pSeqTokenized[pTokenizedNames], dtype=torch.long).to(device), \
                        "aminoCtr":torch.tensor(self.pContFeat[pTokenizedNames], dtype=torch.float32).to(device), \
                        "atomFea":torch.tensor(self.dGraphFeat[dTokenizedNames], dtype=torch.float32).to(device), \
                        "atomFin":torch.tensor(self.dFinprFeat[dTokenizedNames], dtype=torch.float32).to(device), \
                        }, torch.tensor([i[2] for i in edges], dtype=torch.float32).to(device)

    def one_epoch_batch_data_stream(self, batchSize=32, type='valid', device=torch.device('cpu')):

        if type=='train':
            idList = list(self.trainIdList)
        elif type=='valid':
            idList = list(self.validIdList)
        else:
            idList = list(self.testIdList)

        for i in range((len(idList)+batchSize-1)//batchSize):
            samples = idList[i*batchSize:(i+1)*batchSize]
            edges = self.eSeqData[samples]
            pTokenizedNames,dTokenizedNames = [i[0] for i in edges],[i[1] for i in edges]

            yield {
                    "aminoSeq":torch.tensor(self.pSeqTokenized[pTokenizedNames], dtype=torch.long).to(device), \
                    "aminoCtr":torch.tensor(self.pContFeat[pTokenizedNames], dtype=torch.float32).to(device), \
                    "atomFea":torch.tensor(self.dGraphFeat[dTokenizedNames], dtype=torch.float32).to(device), \
                    "atomFin":torch.tensor(self.dFinprFeat[dTokenizedNames], dtype=torch.float32).to(device), \
                    }, torch.tensor([i[2] for i in edges], dtype=torch.float32).to(device)

    def handle_cold_start(self):
        """
        Handle cold-start setting by ensuring validation and test sets contain only unseen proteins and drugs.
        Removes edges from training that involve proteins or drugs that appear in validation or test sets.
        """
        print("Handling cold-start setting...")
        
        # Get the initial edges from the data
        if isinstance(self.eSeqData, dict):
            # For DataClass
            train_edges = np.array(self.eSeqData['train'])
            valid_edges = np.array(self.eSeqData['valid'])
            test_edges = np.array(self.eSeqData['test'])
        else:
            # For DataClass_normal
            train_edges = self.eSeqData[self.trainIdList]
            valid_edges = self.eSeqData[self.validIdList]
            test_edges = self.eSeqData[self.testIdList]
        
        print(f"\nInitial split sizes:")
        print(f"Train: {len(train_edges)}")
        print(f"Valid: {len(valid_edges)}")
        print(f"Test: {len(test_edges)}")
        
        # Get unique proteins and drugs from each split
        train_proteins = set(train_edges[:, 0])
        train_drugs = set(train_edges[:, 1])
        valid_proteins = set(valid_edges[:, 0])
        valid_drugs = set(valid_edges[:, 1])
        test_proteins = set(test_edges[:, 0])
        test_drugs = set(test_edges[:, 1])
        
        # Count internal duplications (proteins/drugs that appear multiple times within the same split)
        def count_internal_duplicates(edges):
            protein_counts = np.bincount(edges[:, 0])
            drug_counts = np.bincount(edges[:, 1])
            return (np.sum(protein_counts > 1), np.sum(drug_counts > 1))
        
        train_dup = count_internal_duplicates(train_edges)
        valid_dup = count_internal_duplicates(valid_edges)
        test_dup = count_internal_duplicates(test_edges)
        
        print("\nInternal duplication analysis (within each split):")
        print("\nTrain set:")
        print(f"Proteins: {len(train_proteins)} unique, {train_dup[0]} appear multiple times")
        print(f"Drugs: {len(train_drugs)} unique, {train_dup[1]} appear multiple times")
        
        print("\nValid set:")
        print(f"Proteins: {len(valid_proteins)} unique, {valid_dup[0]} appear multiple times")
        print(f"Drugs: {len(valid_drugs)} unique, {valid_dup[1]} appear multiple times")
        
        print("\nTest set:")
        print(f"Proteins: {len(test_proteins)} unique, {test_dup[0]} appear multiple times")
        print(f"Drugs: {len(test_drugs)} unique, {test_dup[1]} appear multiple times")
        
        print("\nCross-split duplication analysis:")
        print("\nProteins:")
        print(f"Train proteins: {len(train_proteins)}")
        print(f"  - Found in validation: {len(train_proteins & valid_proteins)}")
        print(f"  - Found in test: {len(train_proteins & test_proteins)}")
        print(f"  - Found in both valid and test: {len(train_proteins & valid_proteins & test_proteins)}")
        
        print(f"\nValid proteins: {len(valid_proteins)}")
        print(f"  - Found in train: {len(valid_proteins & train_proteins)}")
        print(f"  - Found in test: {len(valid_proteins & test_proteins)}")
        print(f"  - Found in both train and test: {len(valid_proteins & train_proteins & test_proteins)}")
        
        print(f"\nTest proteins: {len(test_proteins)}")
        print(f"  - Found in train: {len(test_proteins & train_proteins)}")
        print(f"  - Found in valid: {len(test_proteins & valid_proteins)}")
        print(f"  - Found in both train and valid: {len(test_proteins & train_proteins & valid_proteins)}")
        
        print("\nDrugs:")
        print(f"Train drugs: {len(train_drugs)}")
        print(f"  - Found in validation: {len(train_drugs & valid_drugs)}")
        print(f"  - Found in test: {len(train_drugs & test_drugs)}")
        print(f"  - Found in both valid and test: {len(train_drugs & valid_drugs & test_drugs)}")
        
        print(f"\nValid drugs: {len(valid_drugs)}")
        print(f"  - Found in train: {len(valid_drugs & train_drugs)}")
        print(f"  - Found in test: {len(valid_drugs & test_drugs)}")
        print(f"  - Found in both train and test: {len(valid_drugs & train_drugs & test_drugs)}")
        
        print(f"\nTest drugs: {len(test_drugs)}")
        print(f"  - Found in train: {len(test_drugs & train_drugs)}")
        print(f"  - Found in valid: {len(test_drugs & valid_drugs)}")
        print(f"  - Found in both train and valid: {len(test_drugs & train_drugs & valid_drugs)}")
        
        # Get unique proteins and drugs from validation and test sets
        valid_test_proteins = valid_proteins | test_proteins
        valid_test_drugs = valid_drugs | test_drugs
        
        print(f"\nProteins in validation/test: {len(valid_test_proteins)}")
        print(f"Drugs in validation/test: {len(valid_test_drugs)}")
        
        # Filter training edges to remove any that involve proteins or drugs from validation/test
        filtered_train_edges = []
        for edge in train_edges:
            p_idx, d_idx = edge[0], edge[1]
            if p_idx not in valid_test_proteins and d_idx not in valid_test_drugs:
                filtered_train_edges.append(edge)
        
        filtered_train_edges = np.array(filtered_train_edges)
        
        print(f"\nFinal split sizes:")
        print(f"Train: {len(filtered_train_edges)}")
        print(f"Valid: {len(valid_edges)}")
        print(f"Test: {len(test_edges)}")
        
        # Update class attributes
        if isinstance(self.eSeqData, dict):
            # For DataClass
            self.eSeqData = {
                'train': filtered_train_edges,
                'valid': valid_edges,
                'test': test_edges
            }
            self.trainSampleNum = len(filtered_train_edges)
            self.validSampleNum = len(valid_edges)
            self.testSampleNum = len(test_edges)
            
            # No need to modify feature matrices as they are indexed by protein/drug ID
            # The edges already contain the correct protein and drug IDs
            
        else:
            # For DataClass_normal
            # Create new indices that maintain the order of the original data
            new_train_indices = list(range(len(filtered_train_edges)))
            new_valid_indices = list(range(len(filtered_train_edges), len(filtered_train_edges) + len(valid_edges)))
            new_test_indices = list(range(len(filtered_train_edges) + len(valid_edges), 
                                        len(filtered_train_edges) + len(valid_edges) + len(test_edges)))
            
            # Update the indices
            self.trainIdList = new_train_indices
            self.validIdList = new_valid_indices
            self.testIdList = new_test_indices
            
            # Update sample counts
            self.trainSampleNum = len(filtered_train_edges)
            self.validSampleNum = len(valid_edges)
            self.testSampleNum = len(test_edges)
            
            # Update eSeqData to maintain the new order
            self.eSeqData = np.concatenate([filtered_train_edges, valid_edges, test_edges])


class NewNodeHandler:
    def __init__(self, model, feature_extractor):
        self.model = model
        self.feature_extractor = feature_extractor
        
    def process_new_drug(self, smiles):
        """Process a new drug molecule"""
        # Convert SMILES to RDKit molecule
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("Invalid SMILES string")
            
        # Extract features
        atom_features = [graph_features.atom_features(a) for a in mol.GetAtoms()]
        morgan_fp = np.ones((1,))
        DataStructs.ConvertToNumpyArray(AllChem.GetHashedMorganFingerprint(mol, 2, nBits=1024), morgan_fp)
        
        # Get atom sequence
        atom_seq = [a.GetSymbol() for a in mol.GetAtoms()]
        
        return {
            'mol': mol,
            'atom_features': atom_features,
            'morgan_fp': morgan_fp,
            'atom_seq': atom_seq
        }
        
    def process_new_protein(self, sequence):
        """Process a new protein sequence"""
        # Extract character n-grams
        ctr = CountVectorizer(ngram_range=(1, 3), analyzer='char')
        ngram_features = ctr.fit_transform([sequence]).toarray().astype('float32')
        
        # Normalize features
        k1, k2, k3 = [len(i)==1 for i in ctr.get_feature_names_out()], \
                     [len(i)==2 for i in ctr.get_feature_names_out()], \
                     [len(i)==3 for i in ctr.get_feature_names_out()]
        
        ngram_features[:,k1] = (ngram_features[:,k1] - ngram_features[:,k1].mean(axis=1).reshape(-1,1)) / \
                              (ngram_features[:,k1].std(axis=1).reshape(-1,1) + 1e-8)
        ngram_features[:,k2] = (ngram_features[:,k2] - ngram_features[:,k2].mean(axis=1).reshape(-1,1)) / \
                              (ngram_features[:,k2].std(axis=1).reshape(-1,1) + 1e-8)
        ngram_features[:,k3] = (ngram_features[:,k3] - ngram_features[:,k3].mean(axis=1).reshape(-1,1)) / \
                              (ngram_features[:,k3].std(axis=1).reshape(-1,1) + 1e-8)
        
        return {
            'sequence': sequence,
            'ngram_features': ngram_features
        }
        
    def predict_interaction(self, drug_smiles, protein_sequence, device=torch.device('cpu')):
        """Predict interaction between new drug and protein"""
        # Process inputs
        drug_data = self.process_new_drug(drug_smiles)
        protein_data = self.process_new_protein(protein_sequence)
        
        # Prepare model input
        model_input = {
            'aminoSeq': torch.tensor([self.feature_extractor.am2id.get(am, 0) for am in protein_data['sequence']], 
                                   dtype=torch.long).unsqueeze(0).to(device),
            'aminoCtr': torch.tensor(protein_data['ngram_features'], dtype=torch.float32).to(device),
            'atomFea': torch.tensor([drug_data['atom_features']], dtype=torch.float32).to(device),
            'atomFin': torch.tensor(drug_data['morgan_fp'], dtype=torch.float32).to(device)
        }
        
        # Make prediction
        with torch.no_grad():
            prediction = self.model(model_input)
            
        return prediction.item()

# Simple helper to load precomputed CountVectorizer feature names
def load_pcontfeat_vectorizer(json_path=None):
    import os as _os, json as _json
    from paths import RESULTS_DIR
    if json_path is None:
        json_path = str(RESULTS_DIR / "pContFeat_vectorizer_celegans.json")
    if not _os.path.exists(json_path):
        raise FileNotFoundError(f"Vectorizer JSON not found: {json_path}")
    with open(json_path, 'r', encoding='utf-8') as f:
        return _json.load(f)


# Intersection of aminoCtr consensus@500 across GAO, HUMAN, CELEGANS
def find_aminoctr_consensus500_intersection(
    results_dir: str = None,
    save_path=None
):
    """
    Load feature-name dictionaries and overlap results, then compute intersection
    of consensus-all@500 feature tokens across GAO, HUMAN, CELEGANS.

    Expects files:
      - pContFeat_vectorizer_<dataset>.json (for datasets: gao, human, celegans)
      - raw_aminoCtr_overlap_abs_<dataset>_128_3.json (same datasets)

    Returns:
      dict with:
        - tokens: list of common feature tokens
        - indices: {dataset: list of indices aligning to tokens order}
        - counts: {dataset: int}
    Optionally saves JSON to save_path if provided.
    """
    import json as _json
    import os as _os
    import numpy as _np
    from paths import RESULTS_DIR

    if results_dir is None:
        results_dir = str(RESULTS_DIR)

    datasets = ["gao","human","celegans"]

    # Load feature names per dataset
    ds_to_features = {}
    for ds in datasets:
        vec_path = _os.path.join(results_dir, f"pContFeat_vectorizer_{ds}.json")
        if not _os.path.exists(vec_path):
            raise FileNotFoundError(f"Missing vectorizer for {ds}: {vec_path}")
        with open(vec_path, 'r', encoding='utf-8') as f:
            payload = _json.load(f)
        feats = payload.get('feature_names', None)
        if feats is None:
            raise ValueError(f"Vectorizer JSON missing 'feature_names' for {ds}")
        ds_to_features[ds] = feats

    # Load overlap results and extract consensus@500 indices
    ds_to_indices = {}
    for ds in datasets:
        # Gao used 128_3; human and celegans used 256_5
        suffix = "128_3" if ds == "gao" else "256_5"
        res_path = _os.path.join(results_dir, f"raw_aminoCtr_overlap_abs_{ds}_{suffix}.json")
        if not _os.path.exists(res_path):
            raise FileNotFoundError(f"Missing overlap results for {ds}: {res_path}")
        with open(res_path, 'r', encoding='utf-8') as f:
            res = _json.load(f)
        consensus = res.get('consensus_all', {})
        # Keys may be str("500") or int 500; normalize
        k500 = consensus.get('1000') if '1000' in consensus else consensus.get(1000)
        if not k500:
            raise ValueError(f"No consensus@1000 found in results for {ds}")
        idx_list = k500.get('overlap_indices', [])
        if not isinstance(idx_list, list):
            raise ValueError(f"Invalid overlap_indices for {ds}")
        ds_to_indices[ds] = idx_list

    # Map indices -> tokens and compute intersection by token string
    ds_to_tokens = {}
    for ds in datasets:
        feats = ds_to_features[ds]
        idxs = ds_to_indices[ds]
        valid = [int(i) for i in idxs if 0 <= int(i) < len(feats)]
        ds_to_tokens[ds] = { feats[i]: i for i in valid }

    common_tokens = set(ds_to_tokens['gao'].keys()) & set(ds_to_tokens['human'].keys()) & set(ds_to_tokens['celegans'].keys())

    tokens_sorted = sorted(common_tokens)
    out_indices = { ds: [ ds_to_tokens[ds][t] for t in tokens_sorted ] for ds in datasets }

    result = {
        'tokens': tokens_sorted,
        'indices': out_indices,
        'counts': { ds: len(out_indices[ds]) for ds in datasets }
    }

    if save_path is not None:
        try:
            with open(save_path, 'w', encoding='utf-8') as f:
                _json.dump(result, f, indent=2)
        except Exception:
            pass

    return result

# Map a list of amino-acid indices to tokens using loaded id2am
def amino_indices_to_tokens(index_list, dataset='gao', preproc_dir=None):
    """Map amino-acid indices to residue tokens via a preprocessed pickle."""
    import numpy as _np
    from paths import PREPROCESSED_DIR

    if preproc_dir is None:
        preproc_dir = str(PREPROCESSED_DIR)

    if dataset == 'gao':
        loader = DataClass()
        pkl_path = os.path.join(preproc_dir, 'preprocessed_gao.pkl')
    elif dataset == 'human':
        loader = DataClass_normal()
        cand = [
            os.path.join(preproc_dir, 'preprocessed_human.pkl'),
            os.path.join(preproc_dir, 'preprocessed_human1.pkl'),
        ]
        pkl_path = next((p for p in cand if os.path.exists(p)), cand[0])
    else:
        loader = DataClass_normal()
        cand = [
            os.path.join(preproc_dir, 'preprocessed_celegans.pkl'),
            os.path.join(preproc_dir, 'preprocessed_celegans1.pkl'),
            os.path.join(preproc_dir, 'preprocessed_celegans2.pkl'),
            os.path.join(preproc_dir, 'preprocessed_celegans3.pkl'),
        ]
        pkl_path = next((p for p in cand if os.path.exists(p)), cand[0])

    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f'Preprocessed file not found: {pkl_path}')
    loader.load_preprocessed(pkl_path)
    if not hasattr(loader, 'id2am'):
        raise ValueError(f'id2am not found in loaded object for dataset={dataset}')

    id2am = loader.id2am
    idxs = _np.asarray(index_list, dtype=int).tolist()
    tokens = [id2am[i] if 0 <= int(i) < len(id2am) else None for i in idxs]
    return {'dataset': dataset, 'indices': idxs, 'tokens': tokens}


# RDKit helper: extract substructure SMARTS for a (center_atom, radius) environment
def env_to_substructure(mol, center_atom_idx, radius):
    try:
        env_bonds = Chem.FindAtomEnvironmentOfRadiusN(mol, int(radius), int(center_atom_idx))
        # Collect atom indices from bonds
        atoms = set()
        for bidx in env_bonds:
            bd = mol.GetBondWithIdx(bidx)
            atoms.add(bd.GetBeginAtomIdx()); atoms.add(bd.GetEndAtomIdx())
        # Ensure center atom included
        atoms.add(int(center_atom_idx))
        # Handle radius 0 (single atom) without bonds
        if len(env_bonds) == 0:
            at = mol.GetAtomWithIdx(int(center_atom_idx))
            return at.GetSymbol(), [int(center_atom_idx)]
        submol = Chem.PathToSubmol(mol, env_bonds)
        smarts = Chem.MolToSmarts(submol) if submol is not None else None
        return smarts, sorted(list(atoms))
    except Exception:
        return None, []
