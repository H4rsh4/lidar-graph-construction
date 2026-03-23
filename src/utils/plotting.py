import os
import json
import matplotlib.pyplot as plt

def plot_accuracy_vs_severity(results_file, out_dir):
    with open(results_file, 'r') as f:
        results = json.load(f)
        
    corruptions = ['gaussian', 'dropout', 'occlusion']
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    
    clean_acc = results.get('clean', {}).get('0', 0.0)
    
    for i, c in enumerate(corruptions):
        if c in results:
            sevs = sorted([int(k) for k in results[c].keys()])
            accs = [results[c][str(s)] for s in sevs]
            
            axes[i].plot([0] + sevs, [clean_acc] + accs, marker='o', linewidth=2)
            axes[i].set_title(f'Accuracy under {c.capitalize()}')
            axes[i].set_xlabel('Severity')
            axes[i].set_ylabel('Accuracy')
            axes[i].set_ylim(0, 1.0)
            axes[i].grid(True, linestyle='--', alpha=0.7)
            
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'decay_curves.png'))
    plt.close()
    print(f"Plot saved to {os.path.join(out_dir, 'decay_curves.png')}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=str, required=True)
    parser.add_argument('--out_dir', type=str, required=True)
    args = parser.parse_args()
    
    os.makedirs(args.out_dir, exist_ok=True)
    plot_accuracy_vs_severity(args.results, args.out_dir)
