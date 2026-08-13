import numpy as np
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

def get_atom_feature_mapping():
    """
    Get the mapping of atom feature indices to their chemical meanings.
    Based on DeepChem's graph_features.get_feature_list() for accurate feature names.
    """
    try:
        from deepchem.feat import graph_features
        from rdkit import Chem
        
        # Create a simple molecule to get an atom
        mol = Chem.MolFromSmiles("C")
        atom = mol.GetAtomWithIdx(0)
        
        # Get the actual feature names from DeepChem
        feature_names = graph_features.get_feature_list(atom)
        
        # Create the mapping
        atom_feature_mapping = {}
        for i, name in enumerate(feature_names):
            atom_feature_mapping[i] = name
        
        print(f"Successfully loaded {len(atom_feature_mapping)} features from DeepChem")
        return atom_feature_mapping
        
    except ImportError:
        print("DeepChem not available, using fallback mapping")
        # Fallback mapping (partial)
        atom_feature_mapping = {
            # First 6 features (basic atom properties)
            0: "Atomic Number",
            1: "Degree (number of bonds)", 
            2: "Formal Charge",
            3: "Implicit Valence",
            4: "Explicit Valence", 
            5: "Is Aromatic",
            
            # Next features (one-hot encodings)
            6: "Is Hydrogen",
            7: "Is Carbon",
            8: "Is Nitrogen", 
            9: "Is Oxygen",
            10: "Is Fluorine",
            11: "Is Phosphorus",
            12: "Is Sulfur",
            13: "Is Chlorine", 
            14: "Is Bromine",
            15: "Is Iodine",
            
            # Hybridization features
            16: "sp hybridization",
            17: "sp2 hybridization", 
            18: "sp3 hybridization",
            19: "sp3d hybridization",
            20: "sp3d2 hybridization",
            
            # Ring features
            21: "Is in ring of size 3",
            22: "Is in ring of size 4", 
            23: "Is in ring of size 5",
            24: "Is in ring of size 6",
            25: "Is in ring of size 7",
            26: "Is in ring of size 8",
            
            # Bond features
            27: "Is single bonded",
            28: "Is double bonded",
            29: "Is triple bonded",
            30: "Is aromatic bonded",
            
            # Additional features (31-74)
            # These include various chemical descriptors
            31: "Chirality feature 1",
            32: "Chirality feature 2", 
            33: "Radical feature",
            34: "Isotope feature",
            35: "Ring aromaticity feature",
            36: "Ring saturation feature",
            37: "Ring size feature",
            38: "Ring count feature",
            39: "Ring aromaticity count",
            40: "Ring saturation count",
            
            # More features (41-74) - these are additional chemical descriptors
            # The exact meaning depends on DeepChem version
            41: "Additional feature 41",
            42: "Additional feature 42",
            43: "Additional feature 43",
            44: "Additional feature 44",
            45: "Additional feature 45",
            46: "Additional feature 46",
            47: "Additional feature 47",
            48: "Additional feature 48",
            49: "Additional feature 49",
            50: "Additional feature 50",
            
            # Features 51-74: More chemical descriptors
            51: "Additional feature 51",
            52: "Additional feature 52",
            53: "Additional feature 53",
            54: "Additional feature 54",
            55: "Additional feature 55",
            56: "Additional feature 56",
            57: "Additional feature 57",
            58: "Additional feature 58",
            59: "Additional feature 59",
            60: "Additional feature 60",
            
            61: "Additional feature 61",
            62: "Additional feature 62",
            63: "Additional feature 63",
            64: "Additional feature 64",
            65: "Additional feature 65",
            66: "Additional feature 66",
            67: "Additional feature 67",
            68: "Additional feature 68",
            69: "Additional feature 69",
            70: "Additional feature 70",
            
            71: "Additional feature 71",
            72: "Additional feature 72",
            73: "Additional feature 73",
            74: "Additional feature 74"
        }
        
        return atom_feature_mapping

def analyze_atom_feature_importance(atom_feature_importance, feature_type_importance=None):
    """
    Analyze the importance of each atom feature type.
    
    Args:
        atom_feature_importance: Array of importance scores for each atom position
        feature_type_importance: Array of importance scores for each feature type (6 features)
    """
    feature_mapping = get_atom_feature_mapping()
    
    print("=== Atom Feature Analysis ===")
    print("\nFeature Type Mapping:")
    for idx, feature_name in feature_mapping.items():
        print(f"  Feature {idx}: {feature_name}")
    
    if feature_type_importance is not None:
        # Convert to numpy array if it's a list
        if isinstance(feature_type_importance, list):
            feature_type_importance = np.array(feature_type_importance)
        
        print(f"\n=== Feature Type Importance Analysis ===")
        print("Top 6 features by importance:")
        for idx in feature_type_importance.argsort()[::-1]:
            if idx in feature_mapping:  # Only process valid feature indices
                feature_name = feature_mapping[idx]
                importance = feature_type_importance[idx]
                print(f"  {feature_name}: {importance:.6f}")
            else:
                print(f"  Feature {idx} (unknown): {feature_type_importance[idx]:.6f}")
        
        # Create visualization
        plt.figure(figsize=(12, 5))
        
        # Plot 1: Feature type importance
        plt.subplot(1, 2, 1)
        feature_names = [feature_mapping.get(i, f"Feature_{i}") for i in range(len(feature_type_importance))]
        plt.bar(range(len(feature_type_importance)), feature_type_importance)
        plt.xticks(range(len(feature_type_importance)), feature_names, rotation=45, ha='right')
        plt.title('Atom Feature Type Importance')
        plt.ylabel('Importance Score')
        plt.xlabel('Feature Type')
        
        # Plot 2: Feature type importance (sorted)
        plt.subplot(1, 2, 2)
        sorted_indices = feature_type_importance.argsort()[::-1]
        sorted_importance = feature_type_importance[sorted_indices]
        sorted_names = [feature_mapping.get(i, f"Feature_{i}") for i in sorted_indices]
        
        plt.bar(range(len(feature_type_importance)), sorted_importance)
        plt.xticks(range(len(feature_type_importance)), sorted_names, rotation=45, ha='right')
        plt.title('Atom Feature Type Importance (Sorted)')
        plt.ylabel('Importance Score')
        plt.xlabel('Feature Type')
        
        plt.tight_layout()
        plt.savefig('atom_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    if atom_feature_importance is not None:
        # Convert to numpy array if it's a list
        if isinstance(atom_feature_importance, list):
            atom_feature_importance = np.array(atom_feature_importance)
        
        print(f"\n=== Atom Position Importance Analysis ===")
        print(f"Number of atoms analyzed: {len(atom_feature_importance)}")
        print(f"Most important atom positions:")
        for idx in atom_feature_importance.argsort()[::-1][:10]:
            print(f"  Atom Position {idx}: {atom_feature_importance[idx]:.6f}")
        
        # Create atom position visualization
        plt.figure(figsize=(15, 5))
        
        # Plot 1: Atom position importance
        plt.subplot(1, 3, 1)
        plt.bar(range(len(atom_feature_importance)), atom_feature_importance)
        plt.title('Atom Position Importance')
        plt.xlabel('Atom Position')
        plt.ylabel('Importance Score')
        
        # Plot 2: Top atom positions
        plt.subplot(1, 3, 2)
        top_n = min(20, len(atom_feature_importance))
        top_indices = atom_feature_importance.argsort()[-top_n:]
        top_importance = atom_feature_importance[top_indices]
        plt.bar(range(top_n), top_importance)
        plt.title(f'Top {top_n} Atom Positions')
        plt.xlabel('Rank')
        plt.ylabel('Importance Score')
        
        # Plot 3: Distribution
        plt.subplot(1, 3, 3)
        plt.hist(atom_feature_importance, bins=30, alpha=0.7)
        plt.title('Atom Position Importance Distribution')
        plt.xlabel('Importance Score')
        plt.ylabel('Frequency')
        
        plt.tight_layout()
        plt.savefig('atom_position_importance.png', dpi=300, bbox_inches='tight')
        plt.show()

def interpret_atom_feature_importance(feature_type_importance):
    """
    Provide chemical interpretation of atom feature importance.
    """
    feature_mapping = get_atom_feature_mapping()
    
    # Convert to numpy array if it's a list
    if isinstance(feature_type_importance, list):
        feature_type_importance = np.array(feature_type_importance)
    
    print("\n=== Chemical Interpretation ===")
    
    # Sort features by importance
    sorted_indices = feature_type_importance.argsort()[::-1]
    
    for i, idx in enumerate(sorted_indices):
        if idx in feature_mapping:
            feature_name = feature_mapping[idx]
        else:
            feature_name = f"Feature_{idx}"
        importance = feature_type_importance[idx]
        
        print(f"\n{i+1}. {feature_name} (Importance: {importance:.6f})")
        
        if feature_name == "Atomic Number":
            print("   → Represents the chemical element (C=6, N=7, O=8, etc.)")
            print("   → High importance suggests the model cares about specific elements")
        elif feature_name == "Degree (number of bonds)":
            print("   → Represents how many bonds an atom has")
            print("   → High importance suggests connectivity patterns matter")
        elif feature_name == "Formal Charge":
            print("   → Represents the formal charge of the atom")
            print("   → High importance suggests charged groups are important")
        elif feature_name == "Hybridization":
            print("   → Represents sp, sp2, sp3 hybridization")
            print("   → High importance suggests molecular geometry matters")
        elif feature_name == "Implicit Valence":
            print("   → Represents the implicit valence of the atom")
            print("   → High importance suggests valence patterns matter")
        elif feature_name == "Is Aromatic (0/1)":
            print("   → Binary feature indicating if atom is in aromatic ring")
            print("   → High importance suggests aromaticity is crucial for DTI")
        else:
            print("   → Unknown feature type")

def create_comprehensive_analysis(atom_position_importance, feature_type_importance):
    """
    Create a comprehensive analysis combining both atom position and feature type importance.
    """
    print("\n=== Comprehensive Atom Feature Analysis ===")
    
    # Convert to numpy arrays if they're lists
    if isinstance(atom_position_importance, list):
        atom_position_importance = np.array(atom_position_importance)
    if isinstance(feature_type_importance, list):
        feature_type_importance = np.array(feature_type_importance)
    
    # Create a 2D importance matrix (atoms x features)
    # This would require the full 3D attribution tensor
    print("Note: For full 2D analysis, you would need the complete attribution tensor")
    print("showing importance for each atom-feature combination.")
    
    # Show summary statistics
    print(f"\nSummary Statistics:")
    print(f"Atom Position Importance:")
    print(f"  Mean: {np.mean(atom_position_importance):.6f}")
    print(f"  Std:  {np.std(atom_position_importance):.6f}")
    print(f"  Max:  {np.max(atom_position_importance):.6f}")
    print(f"  Min:  {np.min(atom_position_importance):.6f}")
    
    print(f"\nFeature Type Importance:")
    print(f"  Mean: {np.mean(feature_type_importance):.6f}")
    print(f"  Std:  {np.std(feature_type_importance):.6f}")
    print(f"  Max:  {np.max(feature_type_importance):.6f}")
    print(f"  Min:  {np.min(feature_type_importance):.6f}")
    
    # Create combined visualization
    plt.figure(figsize=(15, 10))
    
    # Plot 1: Feature type importance
    plt.subplot(2, 3, 1)
    feature_mapping = get_atom_feature_mapping()
    feature_names = [feature_mapping.get(i, f"Feature_{i}") for i in range(len(feature_type_importance))]
    plt.bar(range(len(feature_type_importance)), feature_type_importance)
    plt.xticks(range(len(feature_type_importance)), feature_names, rotation=45, ha='right')
    plt.title('Feature Type Importance')
    plt.ylabel('Importance Score')
    
    # Plot 2: Atom position importance
    plt.subplot(2, 3, 2)
    plt.bar(range(len(atom_position_importance)), atom_position_importance)
    plt.title('Atom Position Importance')
    plt.xlabel('Atom Position')
    plt.ylabel('Importance Score')
    
    # Plot 3: Feature type importance (sorted)
    plt.subplot(2, 3, 3)
    sorted_indices = feature_type_importance.argsort()[::-1]
    sorted_importance = feature_type_importance[sorted_indices]
    sorted_names = [feature_mapping.get(i, f"Feature_{i}") for i in sorted_indices]
    plt.bar(range(len(feature_type_importance)), sorted_importance)
    plt.xticks(range(len(feature_type_importance)), sorted_names, rotation=45, ha='right')
    plt.title('Feature Type Importance (Sorted)')
    plt.ylabel('Importance Score')
    
    # Plot 4: Top atom positions
    plt.subplot(2, 3, 4)
    top_n = min(20, len(atom_position_importance))
    top_indices = atom_position_importance.argsort()[-top_n:]
    top_importance = atom_position_importance[top_indices]
    plt.bar(range(top_n), top_importance)
    plt.title(f'Top {top_n} Atom Positions')
    plt.xlabel('Rank')
    plt.ylabel('Importance Score')
    
    # Plot 5: Distribution of atom position importance
    plt.subplot(2, 3, 5)
    plt.hist(atom_position_importance, bins=30, alpha=0.7)
    plt.title('Atom Position Distribution')
    plt.xlabel('Importance Score')
    plt.ylabel('Frequency')
    
    # Plot 6: Feature type vs atom position correlation
    plt.subplot(2, 3, 6)
    plt.scatter(range(len(feature_type_importance)), feature_type_importance, s=100, alpha=0.7)
    plt.title('Feature Type Importance')
    plt.xlabel('Feature Index')
    plt.ylabel('Importance Score')
    for i, name in enumerate(feature_names):
        plt.annotate(name, (i, feature_type_importance[i]), xytext=(5, 5), 
                    textcoords='offset points', fontsize=8, rotation=45)
    
    plt.tight_layout()
    plt.savefig('comprehensive_atom_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """
    Example usage of the atom feature analysis.
    """
    print("=== Atom Feature Importance Analysis ===")
    
    # Get the feature mapping
    feature_mapping = get_atom_feature_mapping()
    num_features = len(feature_mapping)
    
    # Example data (replace with your actual results)
    # These would come from your DTI analysis
    example_atom_position_importance = np.random.rand(50)  # 50 atoms
    example_feature_type_importance = np.random.rand(num_features)  # Use actual number of features
    
    print("Using example data - replace with your actual results!")
    print(f"Number of features from DeepChem: {num_features}")
    
    # Run the analysis
    analyze_atom_feature_importance(example_atom_position_importance, example_feature_type_importance)
    interpret_atom_feature_importance(example_feature_type_importance)
    create_comprehensive_analysis(example_atom_position_importance, example_feature_type_importance)
    
    print(f"\n=== Instructions ===")
    print("1. Replace example data with your actual atom feature importance scores")
    print("2. Run the script to get chemical interpretation of atom features")
    print("3. The script will show which atom features are most important for DTI")
    print(f"4. DeepChem provides {num_features} features per atom with comprehensive chemical information")
    print("5. Feature names are loaded directly from DeepChem for accuracy")

if __name__ == "__main__":
    main() 