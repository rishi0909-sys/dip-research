import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from retinex import apply_retinex_color
from enhancement import proposed_enhanced_retinex, apply_clahe
from metrics import calculate_mse, calculate_psnr, calculate_weighted_psnr

def find_crop_regions(img):
    """Find a dark region and an edge-heavy region for zooming."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    crop_size = min(150, min(h, w) // 4)
    
    # Simple grid search for darkest and edgiest
    step = crop_size // 2
    min_mean = float('inf')
    max_edge = -1
    dark_pt = (0, 0)
    edge_pt = (0, 0)
    
    edges = cv2.Canny(gray, 100, 200)
    
    for y in range(0, h - crop_size, step):
        for x in range(0, w - crop_size, step):
            patch = gray[y:y+crop_size, x:x+crop_size]
            edge_patch = edges[y:y+crop_size, x:x+crop_size]
            
            p_mean = np.mean(patch)
            e_sum = np.sum(edge_patch)
            
            if p_mean < min_mean:
                min_mean = p_mean
                dark_pt = (x, y)
                
            if e_sum > max_edge:
                max_edge = e_sum
                edge_pt = (x, y)
                
    return dark_pt, edge_pt, crop_size

def generate_comparison_image(img_name, orig, basic, enhanced, baseline, output_dir):
    dark_pt, edge_pt, c_size = find_crop_regions(orig)
    
    images = [orig, basic, enhanced, baseline]
    titles = ["Original", "Basic Retinex", "Proposed (Full)", "Baseline (CLAHE)"]
    
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    
    for i, (img, title) in enumerate(zip(images, titles)):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Row 1: Full
        ax = axes[0, i]
        ax.imshow(rgb)
        ax.set_title(title, fontsize=14)
        ax.axis('off')
        
        # Draw rectangles for context
        import matplotlib.patches as patches
        rect_dark = patches.Rectangle(dark_pt, c_size, c_size, linewidth=3, edgecolor='b', facecolor='none')
        rect_edge = patches.Rectangle(edge_pt, c_size, c_size, linewidth=3, edgecolor='r', facecolor='none')
        ax.add_patch(rect_dark)
        ax.add_patch(rect_edge)
        
        # Row 2: Dark crop (Blue)
        x, y = dark_pt
        crop_dark = rgb[y:y+c_size, x:x+c_size]
        axes[1, i].imshow(crop_dark)
        axes[1, i].set_title("Zoomed Dark Region")
        for spine in axes[1, i].spines.values(): spine.set_edgecolor('blue'); spine.set_linewidth(3)
        axes[1, i].set_xticks([]); axes[1, i].set_yticks([])
        
        # Row 3: Edge crop (Red)
        x, y = edge_pt
        crop_edge = rgb[y:y+c_size, x:x+c_size]
        axes[2, i].imshow(crop_edge)
        axes[2, i].set_title("Zoomed Edge Region")
        for spine in axes[2, i].spines.values(): spine.set_edgecolor('red'); spine.set_linewidth(3)
        axes[2, i].set_xticks([]); axes[2, i].set_yticks([])

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"comparison_{img_name}.png"), dpi=300)
    plt.close()

def generate_graphs(df_main, df_abl, out_dir):
    # Line plot per image PSNR
    plt.figure(figsize=(12, 6))
    for method in df_main['Method'].unique():
        data = df_main[df_main['Method'] == method]
        plt.plot(data['Image'], data['PSNR'], marker='o', linewidth=2, label=method)
    plt.title('PSNR Comparison Per Image')
    plt.ylabel('PSNR (dB)')
    plt.xticks(rotation=45, ha='right')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'psnr_line_plot.png'))
    plt.close()
    
    # Bar avg PSNR
    avg_psnr = df_main.groupby('Method')['PSNR'].mean().reset_index()
    plt.figure(figsize=(8, 6))
    plt.bar(avg_psnr['Method'], avg_psnr['PSNR'])
    plt.title('Average PSNR across all images')
    plt.ylabel('PSNR (dB)')
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'psnr_avg_bar.png'))
    plt.close()
    
    # Bar avg MSE
    avg_mse = df_main.groupby('Method')['MSE'].mean().reset_index()
    plt.figure(figsize=(8, 6))
    plt.bar(avg_mse['Method'], avg_mse['MSE'])
    plt.title('Average MSE across all images')
    plt.ylabel('MSE')
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'mse_avg_bar.png'))
    plt.close()
    
    # Ablation graph
    avg_abl = df_abl.groupby('Variant')['PSNR'].mean().reset_index()
    # Sort logically
    order = ["Basic", "Region Only", "Region + Edge", "Full Model"]
    avg_abl['Variant'] = pd.Categorical(avg_abl['Variant'], categories=order, ordered=True)
    avg_abl = avg_abl.sort_values('Variant')
    
    plt.figure(figsize=(8, 6))
    plt.plot(avg_abl['Variant'], avg_abl['PSNR'], marker='s', markersize=10, linestyle='-', linewidth=2)
    plt.title('Ablation Study: Average PSNR per Variant')
    plt.ylabel('PSNR (dB)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'ablation_study.png'))
    plt.close()

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dirs = {
        "input": os.path.join(base_dir, "data", "input"),
        "out_basic": os.path.join(base_dir, "data", "output", "basic"),
        "out_enhanced": os.path.join(base_dir, "data", "output", "enhanced"),
        "out_baseline": os.path.join(base_dir, "data", "output", "baseline"),
        "comparisons": os.path.join(base_dir, "results", "comparisons"),
        "tables": os.path.join(base_dir, "results", "tables"),
        "graphs": os.path.join(base_dir, "results", "graphs")
    }
    
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
        
    main_results = []
    ablation_results = []
    
    files = [f for f in os.listdir(dirs["input"]) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if not files:
        print("No images found in data/input. Please add some and run again.")
        return
        
    print(f"Found {len(files)} images to process.")
    
    for file in files:
        print(f"--- Processing: {file} ---")
        try:
            filepath = os.path.join(dirs["input"], file)
            orig = cv2.imread(filepath)
            if orig is None:
                print(f"Skipping {file}: Invalid image format.")
                continue
            
            # Resize if too large for performance
            h, w = orig.shape[:2]
            if max(h, w) > 1024:
                scale = 1024.0 / max(h, w)
                orig = cv2.resize(orig, (int(w*scale), int(h*scale)))
                
            # Run Methods
            basic = apply_retinex_color(orig)
            clahe = apply_clahe(orig)
            
            abl_region = proposed_enhanced_retinex(orig, 'region_only')
            abl_edge = proposed_enhanced_retinex(orig, 'region_edge')
            full_model = proposed_enhanced_retinex(orig, 'full_model')
            
            # Save final images
            cv2.imwrite(os.path.join(dirs["out_basic"], file), basic)
            cv2.imwrite(os.path.join(dirs["out_baseline"], file), clahe)
            cv2.imwrite(os.path.join(dirs["out_enhanced"], file), full_model)
            
            # Generate Visual Proof
            generate_comparison_image(file, orig, basic, full_model, clahe, dirs["comparisons"])
            
            # Record Metrics for main methods
            methods_dict = {
                "Basic Retinex": basic,
                "Baseline (CLAHE)": clahe,
                "Proposed": full_model
            }
            
            for m_name, m_img in methods_dict.items():
                mse = calculate_mse(orig, m_img)
                psnr = calculate_psnr(orig, m_img)
                wpsnr = calculate_weighted_psnr(orig, m_img)
                main_results.append({"Image": file, "Method": m_name, "MSE": mse, "PSNR": psnr, "WPSNR": wpsnr})
                
            # Record Metrics for ablation
            abl_dict = {
                "Basic": basic,
                "Region Only": abl_region,
                "Region + Edge": abl_edge,
                "Full Model": full_model
            }
            for a_name, a_img in abl_dict.items():
                psnr = calculate_psnr(orig, a_img)
                mse = calculate_mse(orig, a_img)
                ablation_results.append({"Image": file, "Variant": a_name, "PSNR": psnr, "MSE": mse})
                
        except Exception as e:
            print(f"Error processing {file}: {e}")
            
    if not main_results:
        print("No results generated.")
        return
        
    # Save CSVs
    df_main = pd.DataFrame(main_results)
    df_main.to_csv(os.path.join(dirs["tables"], "results.csv"), index=False)
    
    df_abl = pd.DataFrame(ablation_results)
    df_abl.to_csv(os.path.join(dirs["tables"], "ablation.csv"), index=False)
    
    # Statistical Analysis
    print("\n================ STATISTICAL ANALYSIS ================\n")
    summary = df_main.groupby('Method')[['PSNR', 'MSE', 'WPSNR']].agg(['mean', 'std'])
    print(summary)
    
    try:
        basic_psnr = df_main[df_main['Method'] == 'Basic Retinex']['PSNR'].mean()
        prop_psnr = df_main[df_main['Method'] == 'Proposed']['PSNR'].mean()
        diff = prop_psnr - basic_psnr
        
        print(f"\nCONCLUSION: The proposed method improves average PSNR by {diff:.2f} dB compared to Basic Retinex.\n")
    except KeyError:
        pass
        
    # Generate Graphs
    print("Generating graphs...")
    generate_graphs(df_main, df_abl, dirs["graphs"])
    print("Done. All results saved.")

if __name__ == "__main__":
    main()
