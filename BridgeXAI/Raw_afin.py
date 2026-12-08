import warnings
warnings.filterwarnings("ignore")
import os
import pickle
import json
from collections import defaultdict, Counter
from progress import pbar as tqdm  # tqdm when installed, plain counter otherwise
from utils import *
from paths import PREPROCESSED_DIR, ROOT

try:
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem import Descriptors
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    print("Warning: RDKit not available. SMARTS mapping will be limited.")

def _iter_bit_scores(scores):
    """Yield (bit_index, score) for either a dense list of length n_bits or a
    sparse {bit_index: score} mapping. The exporter writes the sparse form,
    which keeps the dumps small; older dense dumps still work."""
    if isinstance(scores, dict):
        for k, v in scores.items():
            try:
                yield int(k), float(v)
            except (TypeError, ValueError):
                continue
    else:
        for i, v in enumerate(scores):
            yield int(i), float(v)


def _get_bit_score(scores, bit_idx):
    """Return the score for one bit, or None when the bit is absent."""
    if isinstance(scores, dict):
        for key in (str(bit_idx), bit_idx):
            if key in scores:
                return float(scores[key])
        return None
    if bit_idx < 0 or bit_idx >= len(scores):
        return None
    return float(scores[bit_idx])


def load_xai_results(dataset_name):
    """Load XAI results from JSON file"""
    results_file = str(ROOT / "results2" / f"per_molecule_atomfin_xai_results_{dataset_name}.json")
    
    if os.path.exists(results_file):
        print(f"Loading XAI results for {dataset_name}...")
        with open(results_file, 'r') as f:
            results = json.load(f)
        print(f"  ✓ Loaded {results['total_molecules_processed']} molecules from {results['num_runs']} runs")
        return results
    else:
        print(f"  ✗ Results file not found: {results_file}")
        return None

def load_dataset_with_bitinfo(dataset_name, file_path):
    """Load a dataset with bitInfo"""
    print(f"Loading {dataset_name} dataset with bitInfo...")
    
    if dataset_name == 'gao':
        dataClass = DataClass()
    else:  # human or celegans
        dataClass = DataClass_normal()
    
    dataClass.load_preprocessed(load_path=file_path)
    
    # Check if bitInfo is available
    if hasattr(dataClass, 'dFinprBitInfo'):
        print(f"  ✓ bitInfo available: {len(dataClass.dFinprBitInfo)} molecules")
        return dataClass
    else:
        print(f"  ✗ No bitInfo found")
        return None

def env_to_substructure(mol, center_atom, radius):
    """Extract SMARTS from atom environment using RDKit"""
    if not RDKIT_AVAILABLE:
        return None, []
    
    try:
        # Get atom environment
        env = Chem.FindAtomEnvironmentOfRadiusN(mol, int(radius), int(center_atom))
        # Handle radius 0 (single atom)
        if len(env) == 0:
            at = mol.GetAtomWithIdx(int(center_atom))
            return at.GetSymbol(), [int(center_atom)]
        # Collect unique atom indices from the bond indices in env
        atoms = set()
        for bidx in env:
            bd = mol.GetBondWithIdx(int(bidx))
            atoms.add(bd.GetBeginAtomIdx()); atoms.add(bd.GetEndAtomIdx())
        atoms.add(int(center_atom))
        atom_indices = sorted(list(atoms))
        # Create submol and SMARTS
        submol = Chem.PathToSubmol(mol, env)
        if submol:
            smarts = Chem.MolToSmarts(submol)
            return smarts, atom_indices
    except Exception as e:
        print(f"    Warning: Error generating SMARTS for atom {center_atom}, radius {radius}: {e}")
    
    return None, []

def map_attributions_to_substructures(dataClass, xai_results):
    """Map attribution scores to substructures using bitInfo - separate by run and method"""
    print(f"Mapping attributions to substructures (all bits, per run and method)...")
    
    if not hasattr(dataClass, 'dFinprBitInfo'):
        print("  ✗ No bitInfo available for substructure mapping")
        return None
    
    # Determine test-set molecule indices (drug indices) only
    test_mol_indices = set()
    try:
        if isinstance(dataClass.eSeqData, dict):  # GAO style
            test_edges = dataClass.eSeqData.get('test', [])
            for e in test_edges:
                # e: [p_idx, d_idx, label]
                if isinstance(e, (list, tuple)) and len(e) >= 2:
                    test_mol_indices.add(int(e[1]))
        else:  # Human/C.elegans style arrays
            # Prefer a genuine test fold when preprocessing created one
            # (--test-size > 0); fall back to the valid fold otherwise.
            id_list = getattr(dataClass, 'testIdList', None) or getattr(dataClass, 'validIdList', [])
            if hasattr(dataClass, 'eSeqData') and len(id_list) > 0:
                edges = dataClass.eSeqData[id_list]
                for e in edges:
                    if len(e) >= 2:
                        test_mol_indices.add(int(e[1]))
    except Exception:
        # Fallback to allow processing even if splits unavailable
        test_mol_indices = set(range(len(getattr(dataClass, 'dFinprBitInfo', []))))

    # Structure: run -> method -> bit_idx -> [scores]
    run_method_bit_scores = {}
    
    for run_idx, run_data in enumerate(xai_results['runs']):
        run_method_bit_scores[run_idx] = {}
        
        for mol_key, mol_data in run_data['molecule_scores'].items():
            # Ensure mol_key is an integer for direct indexing into dFinprBitInfo
            try:
                mol_idx = int(mol_key)
            except ValueError:
                print(f"  Warning: Skipping molecule {mol_key} as its key is not an integer index.")
                continue

            # Check if bitInfo exists for this molecule
            if mol_idx >= len(dataClass.dFinprBitInfo) or not dataClass.dFinprBitInfo[mol_idx]:
                continue
            # Restrict to test-set molecules only
            if mol_idx not in test_mol_indices:
                continue

            for method, scores in mol_data['attribution_scores'].items():
                if method not in run_method_bit_scores[run_idx]:
                    run_method_bit_scores[run_idx][method] = defaultdict(list)
                
                # Store all scores for each bit (not just top-k)
                for bit_idx, score in _iter_bit_scores(scores):
                    if bit_idx in dataClass.dFinprBitInfo[mol_idx]:  # Only if bit is active
                        run_method_bit_scores[run_idx][method][bit_idx].append(score)
    
    # Map bits to substructures using bitInfo
    substructure_mapping = {}
    
    if not RDKIT_AVAILABLE:
        print("  Warning: RDKit not available. Cannot generate SMARTS for substructures.")

    # Process each run and method separately
    for run_idx in run_method_bit_scores:
        substructure_mapping[f'run_{run_idx}'] = {}
        
        for method in run_method_bit_scores[run_idx]:
            substructure_mapping[f'run_{run_idx}'][method] = {}
            
            # Get all bits that have scores for this run-method combination
            bit_scores = run_method_bit_scores[run_idx][method]
            
            for bit_idx, scores in tqdm(bit_scores.items(), desc=f"Mapping run {run_idx} - {method}"):
                if scores:  # Only if there are scores
                    mean_score = sum(scores) / len(scores)
                    max_score = max(scores)
                    min_score = min(scores)
                    
                    # Calculate standard deviation
                    variance = sum((x - mean_score)**2 for x in scores) / len(scores)
                    std_score = variance**0.5
                    
                    # Get substructure info for this bit
                    substructure_info = {
                        'bit_index': bit_idx,
                        'mean_score': mean_score,
                        'max_score': max_score,
                        'min_score': min_score,
                        'std_score': std_score,
                        'count': len(scores),
                        'unique_smarts': []
                    }
                    
                    # Collect unique SMARTS for this bit across all molecules that set it
                    unique_smarts_for_bit = {}  # smarts_string -> {'count', 'example_mol_idx', 'example_atom_radius_pairs'}

                    # Find molecules (only from test/valid set) that have this bit active and get their bitInfo
                    for mol_idx in tqdm(test_mol_indices, desc=f"Collect envs bit {bit_idx}", leave=False):
                        if mol_idx < len(dataClass.dFinprBitInfo) and bit_idx in dataClass.dFinprBitInfo[mol_idx]:
                            mol_bitinfo = dataClass.dFinprBitInfo[mol_idx]
                            atom_env_pairs = mol_bitinfo[bit_idx]  # List of (atom_idx, radius) pairs
                            
                            for center_atom, radius in atom_env_pairs:
                                smarts = None
                                atom_indices = []
                                if RDKIT_AVAILABLE:
                                    mol = dataClass.dMolData[mol_idx]
                                    if mol is not None:
                                        smarts, atom_indices = env_to_substructure(mol, center_atom, radius)
                                
                                if smarts is None:
                                    smarts = f"BIT_{bit_idx}_ENV_{center_atom}_{radius}"  # Fallback if RDKit fails or not available

                                if smarts not in unique_smarts_for_bit:
                                    unique_smarts_for_bit[smarts] = {
                                        'count': 0,
                                        'example_mol_idx': mol_idx,
                                        'example_atom_radius_pairs': [center_atom, radius],
                                        'example_atom_indices': atom_indices
                                    }
                                unique_smarts_for_bit[smarts]['count'] += 1
                    
                    substructure_info['unique_smarts'] = [
                        {'smarts': s, 'count': info['count'], 'example_mol_idx': info['example_mol_idx'],
                         'example_atom_radius_pairs': info['example_atom_radius_pairs'],
                         'example_atom_indices': info['example_atom_indices']}
                        for s, info in unique_smarts_for_bit.items()
                    ]
                    substructure_mapping[f'run_{run_idx}'][method][bit_idx] = substructure_info
    
    return substructure_mapping

## Consensus-related functions removed per request.

def save_substructure_results(dataset_name, substructure_mapping, xai_results):
    """Save substructure mapping results to results3 folder"""
    os.makedirs("results3", exist_ok=True)
    
    # Calculate summary statistics
    total_bits_per_run_method = {}
    top_bits_per_run_method = {}
    
    for run_key, run_data in substructure_mapping.items():
        total_bits_per_run_method[run_key] = {}
        top_bits_per_run_method[run_key] = {}
        
        for method, method_data in run_data.items():
            total_bits_per_run_method[run_key][method] = len(method_data)
            
            # Get top 10 bits for this run-method combination
            sorted_bits = sorted(method_data.items(), 
                               key=lambda x: x[1]['mean_score'], reverse=True)[:10]
            top_bits_per_run_method[run_key][method] = [
                {
                    'bit_index': bit_idx,
                    'mean_score': info['mean_score'],
                    'max_score': info['max_score'],
                    'count': info['count'],
                    'unique_smarts_count': len(info.get('unique_smarts', []))
                }
                for bit_idx, info in sorted_bits
            ]
    
    # Prepare results
    results = {
        'dataset': dataset_name,
        'total_molecules_processed': xai_results['total_molecules_processed'],
        'num_runs': xai_results['num_runs'],
        'attribution_methods': xai_results['method_names'],
        'substructure_mapping': substructure_mapping,
        'summary': {
            'total_bits_per_run_method': total_bits_per_run_method,
            'top_10_bits_per_run_method': top_bits_per_run_method
        }
    }
    
    # Save to JSON
    output_file = f"results3/substructure_mapping_{dataset_name}.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"  ✓ Saved substructure mapping to {output_file}")
    return output_file

def write_raw_bit_substructures(dataset_name, dataClass, xai_results, outfile_dir="results3"):
    """Write raw, non-aggregated mappings of every active bit occurrence to substructures.

    One JSON line per (run_idx, method, mol_idx, bit_idx, occurrence), limited to test/valid molecules.
    Fields include the direct attribution score for that bit, and RDKit-derived SMARTS/fragment if available.
    """
    os.makedirs(outfile_dir, exist_ok=True)

    # Determine test-set molecule indices (drug indices) only
    test_mol_indices = set()
    try:
        if isinstance(dataClass.eSeqData, dict):  # GAO style
            test_edges = dataClass.eSeqData.get('test', [])
            for e in test_edges:
                if isinstance(e, (list, tuple)) and len(e) >= 2:
                    test_mol_indices.add(int(e[1]))
        else:  # Human/C.elegans style arrays
            id_list = getattr(dataClass, 'testIdList', None) or getattr(dataClass, 'validIdList', [])
            if hasattr(dataClass, 'eSeqData') and len(id_list) > 0:
                edges = dataClass.eSeqData[id_list]
                for e in edges:
                    if len(e) >= 2:
                        test_mol_indices.add(int(e[1]))
    except Exception:
        test_mol_indices = set(range(len(getattr(dataClass, 'dFinprBitInfo', []))))

    out_path = os.path.join(outfile_dir, f"raw_substructures_{dataset_name}.jsonl")
    num_lines = 0

    with open(out_path, 'w') as fout:
        for run_idx, run_data in enumerate(xai_results.get('runs', [])):
            molecule_scores = run_data.get('molecule_scores', {})
            for mol_key, mol_data in tqdm(molecule_scores.items(), desc=f"Run {run_idx} raw map"):
                try:
                    mol_idx = int(mol_key)
                except ValueError:
                    continue
                if mol_idx not in test_mol_indices:
                    continue
                if mol_idx >= len(dataClass.dFinprBitInfo) or not dataClass.dFinprBitInfo[mol_idx]:
                    continue

                bitinfo_for_mol = dataClass.dFinprBitInfo[mol_idx]
                mol = None
                if RDKIT_AVAILABLE:
                    mol = dataClass.dMolData[mol_idx]

                for method, scores in mol_data.get('attribution_scores', {}).items():
                    # Iterate only active bits for this molecule
                    for bit_idx, occurrences in bitinfo_for_mol.items():
                        score = _get_bit_score(scores, bit_idx)
                        if score is None:
                            continue
                        # Each occurrence is a (center_atom, radius)
                        for center_atom, radius in occurrences:
                            smarts = None
                            atom_indices = []
                            frag = None
                            if RDKIT_AVAILABLE and mol is not None:
                                try:
                                    smarts, atom_indices = env_to_substructure(mol, center_atom, radius)
                                    if atom_indices:
                                        atoms_list = [int(ai) for ai in atom_indices]
                                        try:
                                            if int(center_atom) in atoms_list:
                                                frag = Chem.MolFragmentToSmiles(
                                                    mol,
                                                    atomsToUse=atoms_list,
                                                    rootedAtAtom=int(center_atom),
                                                    canonical=True,
                                                    isomericSmiles=False
                                                )
                                            else:
                                                frag = Chem.MolFragmentToSmiles(
                                                    mol,
                                                    atomsToUse=atoms_list,
                                                    canonical=True,
                                                    isomericSmiles=False
                                                )
                                        except Exception:
                                            frag = None
                                except Exception:
                                    smarts = None
                                    atom_indices = []
                                    frag = None
                            if smarts is None:
                                smarts = f"BIT_{bit_idx}_ENV_{center_atom}_{radius}"
                            if frag is None or len(frag) == 0:
                                frag = f"FRAG_BIT_{bit_idx}_{center_atom}_{radius}"

                            record = {
                                'dataset': dataset_name,
                                'run_idx': run_idx,
                                'method': method,
                                'molecule_index': mol_idx,
                                'bit_index': int(bit_idx),
                                'score': score,
                                'center_atom': int(center_atom),
                                'radius': int(radius),
                                'smarts': smarts,
                                'atom_indices': [int(ai) for ai in atom_indices] if atom_indices else [],
                                'fragment_smiles': frag
                            }
                            fout.write(json.dumps(record) + "\n")
                            num_lines += 1

    print(f"  ✓ Wrote {num_lines} raw substructure mappings to {out_path}")
    return out_path

def aggregate_top_substructures(raw_jsonl_path, out_dir="results3", method_filter=None,
                                min_molecule_support=1, top_k=200):
    """Aggregate most important substructures from raw JSONL.

    Strategy:
      - Optionally filter by attribution method via method_filter (e.g., "IG").
      - For each molecule, keep the max score per fragment_smiles to reduce frequency bias.
      - Sum these per-molecule maxima across molecules to score each fragment.
      - Emit a ranked JSON of top fragments with support and scores.
    """
    os.makedirs(out_dir, exist_ok=True)
    import math

    # First pass: record per-molecule max score per fragment
    from collections import defaultdict
    mol_smiles_max = defaultdict(lambda: defaultdict(float))  # mol_idx -> smiles -> max_score

    with open(raw_jsonl_path, 'r') as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if method_filter and r.get('method') != method_filter:
                continue
            mol_idx = int(r['molecule_index'])
            smiles = r['fragment_smiles']
            score = float(r['score'])
            if score > mol_smiles_max[mol_idx][smiles]:
                mol_smiles_max[mol_idx][smiles] = score

    # Second pass: aggregate across molecules
    frag_scores = defaultdict(lambda: { 'sum_max': 0.0, 'num_molecules': 0 })
    for mol_idx, smiles_map in mol_smiles_max.items():
        for smiles, s in smiles_map.items():
            frag_scores[smiles]['sum_max'] += s
            frag_scores[smiles]['num_molecules'] += 1

    # Filter by minimum molecule support
    filtered = []
    for smiles, v in frag_scores.items():
        if v['num_molecules'] < int(min_molecule_support):
            continue
        sum_max = v['sum_max']
        num_mols = v['num_molecules']
        mean_max = (sum_max / num_mols) if num_mols else 0.0
        weighted_combo = sum_max * math.log1p(num_mols)
        filtered.append({
            'smiles': smiles,
            'score_sum_max': sum_max,
            'num_molecules': num_mols,
            'mean_max': mean_max,
            'weighted_combo': weighted_combo
        })

    top_by_sum = sorted(filtered, key=lambda x: x['score_sum_max'], reverse=True)[:top_k]
    top_by_weighted = sorted(filtered, key=lambda x: x['weighted_combo'], reverse=True)[:top_k]
    low_by_sum = sorted(filtered, key=lambda x: x['score_sum_max'])[:top_k]
    low_by_weighted = sorted(filtered, key=lambda x: x['weighted_combo'])[:top_k]

    out_path = os.path.join(out_dir, os.path.basename(raw_jsonl_path).replace('.jsonl', '_top_fragments.json'))
    with open(out_path, 'w') as f:
        json.dump({
            'source': os.path.basename(raw_jsonl_path),
            'method_filter': method_filter,
            'min_molecule_support': int(min_molecule_support),
            'top_k': int(top_k),
            'scoring': {
                'sum_max': 'Sum of per-molecule max scores',
                'weighted_combo': 'sum_max * log1p(num_molecules)'
            },
            'top_by_sum_max': top_by_sum,
            'top_by_weighted_combo': top_by_weighted,
            'low_by_sum_max': low_by_sum,
            'low_by_weighted_combo': low_by_weighted
        }, f, indent=2)
    print(f"  ✓ Wrote aggregated fragments (top/bottom by sum_max and weighted_combo) to {out_path}")
    return out_path

def process_substructure_mapping():
    """Main function to load data, XAI results, and perform substructure mapping for all datasets."""
    print("="*60)
    print("PROCESSING SUBSTRUCTURE MAPPINGS FROM XAI RESULTS")
    print("="*60)

    datasets_info = [
        {'name': 'gao', 'preprocessed_file': 'preprocessed_gao_withbitinfo.pkl', 'data_class_type': DataClass},
        {'name': 'human', 'preprocessed_file': 'preprocessed_human_withbitinfo.pkl', 'data_class_type': DataClass_normal},
        {'name': 'celegans', 'preprocessed_file': 'preprocessed_celegans_withbitinfo.pkl', 'data_class_type': DataClass_normal},
    ]

    for ds_info in datasets_info:
        dataset_name = ds_info['name']
        preprocessed_path = str(PREPROCESSED_DIR / ds_info['preprocessed_file'])
        data_class_type = ds_info['data_class_type']

        print(f"\n{'-'*50}")
        print(f"Processing {dataset_name.upper()} dataset")
        print(f"{'-'*50}")

        # 1. Load preprocessed dataset with bitInfo
        dataClass = load_dataset_with_bitinfo(dataset_name, preprocessed_path)
        if dataClass is None:
            continue

        # 2. Load XAI results
        xai_results = load_xai_results(dataset_name)
        if xai_results is None:
            continue
        
        # 3. Map attributions to substructures
        substructure_mapping = map_attributions_to_substructures(dataClass, xai_results)
        if substructure_mapping is None:
            continue
        
        # 4. Save substructure mapping results
        output_file = save_substructure_results(dataset_name, substructure_mapping, xai_results)
        
        # Print summary for each run and method
        print("  Summary by run and method:")
        for run_key, run_data in substructure_mapping.items():
            print(f"    {run_key}:")
            for method, method_data in run_data.items():
                print(f"      {method}: {len(method_data)} bits mapped")
                # Show top 3 bits for this run-method combination
                sorted_bits = sorted(method_data.items(), 
                                   key=lambda x: x[1]['mean_score'], reverse=True)[:3]
                for bit_idx, info in sorted_bits:
                    print(f"        Bit {bit_idx}: score={info['mean_score']:.4f}, count={info['count']}")
        
        # Clean up memory
        del dataClass
        del xai_results
        del substructure_mapping
        import gc
        gc.collect()

    print("\n" + "="*60)
    print("SUBSTRUCTURE MAPPING COMPLETED!")
    print("="*60)

    # List generated files
    results3_dir = "results3"
    if os.path.exists(results3_dir):
        generated_files = os.listdir(results3_dir)
        print(f"\nResults saved in {results3_dir}/ directory:")
        for f in sorted(generated_files):
            file_size_mb = os.path.getsize(os.path.join(results3_dir, f)) / (1024 * 1024)
            print(f"- {f} ({file_size_mb:.1f} MB)")
    else:
        print(f"Warning: Output directory {results3_dir} was not created")

if __name__ == '__main__':
    print("="*60)
    print("RUNNING CONSENSUS SUBSTRUCTURE MAPPING (TEST/VALID ONLY)")
    print("="*60)

    datasets_info = [
        {'name': 'gao', 'preprocessed_file': 'preprocessed_gao_withbitinfo.pkl'},
        {'name': 'human', 'preprocessed_file': 'preprocessed_human_withbitinfo.pkl'},
        {'name': 'celegans', 'preprocessed_file': 'preprocessed_celegans_withbitinfo.pkl'},
    ]

    for ds in datasets_info:
        dataset_name = ds['name']
        preprocessed_path = str(PREPROCESSED_DIR / ds['preprocessed_file'])
        print(f"\n{'-'*50}")
        print(f"Dataset: {dataset_name.upper()}")
        print(f"{'-'*50}")

        dataClass = load_dataset_with_bitinfo(dataset_name, preprocessed_path)
        if dataClass is None:
            continue

        xai_results = load_xai_results(dataset_name)
        if xai_results is None:
            continue

        # Emit raw, non-aggregated mappings for test-set molecules only
        raw_out = write_raw_bit_substructures(dataset_name, dataClass, xai_results, outfile_dir="results3")
        print(f"  Raw output: {raw_out}")

        # Aggregate top substructures by fragment SMILES (per-molecule max score) and save
        # You can adjust method_filter (e.g., "IG"), min_molecule_support, and top_k as needed
        agg_out = aggregate_top_substructures(
            raw_jsonl_path=raw_out,
            out_dir="results3",
            method_filter=None,           # or "IG"
            min_molecule_support=1,       # e.g., >= 5 for stronger support
            top_k=200
        )
        print(f"  Aggregated fragments: {agg_out}")

        # Optional: also run the full per-run/method mapping summary (can be large)
        # substructure_mapping = map_attributions_to_substructures(dataClass, xai_results)
        # if substructure_mapping:
        #     save_substructure_results(dataset_name, substructure_mapping, xai_results)

    print("\n" + "="*60)
    print("DONE")
    print("="*60)
