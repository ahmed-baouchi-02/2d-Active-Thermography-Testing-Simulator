import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap, BoundaryNorm
import auto_inputs as entry

input = entry.make_input_reader(sentinel="MANUAL")

def get_number(prompt, min_val, max_val, num_type=int):
    type_name = "whole number" if num_type is int else "number"
    
    while True:
        try:
            # Calls either int() or float() depending on num_type
            value = num_type(input(f"{prompt} ({min_val} < to < {max_val}): "))
            
            if min_val < value < max_val:
                return value
            print(f"Out of range! Please enter a value between {min_val} and {max_val}.")
            
        except ValueError:
            print(f"Invalid input! Please enter a valid {type_name}.")



def get_number_eq(prompt, min_val, max_val, num_type=int):
    type_name = "whole number" if num_type is int else "number"
    
    while True:
        try:
            # Calls either int() or float() depending on num_type
            value = num_type(input(f"{prompt} ({min_val} <= to <= {max_val}): "))
            
            if min_val <= value <= max_val:
                return value
            print(f"Out of range! Please enter a value between {min_val} and {max_val}.")
            
        except ValueError:
            print(f"Invalid input! Please enter a valid {type_name}.")

def nextstep():
    print()
    print('$ $ $ $ $ $ $ $')
    print('Next STEP ==>>')
    print('$ $ $ $ $ $ $ $')
    print('#################################################################')
    return 0

def draw_grid(rows, cols):
    """Draws a gray-filled grid with bold dark lines and 1-based centered indices."""
    # Scale figure size dynamically so cells stay square and readable
    cell_size = 1.2
    fig, ax = plt.subplots(figsize=(cols * cell_size * 2, rows * cell_size))
    
    # Dynamically adjust font size so text fits cleanly in larger grids
    font_size = max(7, min(14, int(55 / max(rows, cols))))

    for r in range(rows):
        for c in range(cols):
            # Position cells from top-left to bottom-right
            x = c
            y = rows - 1 - r
            
            # Draw gray-filled rectangle with bold dark border
            rect = patches.Rectangle(
                (x, y), 1, 1,
                facecolor='#D3D3D3',  # Light gray fill
                edgecolor='#1A1A1A',  # Dark border
                linewidth=2.5         # Bold line thickness
            )
            ax.add_patch(rect)
            
            # Add 1-based index label centered inside the cell
            label = f"({r + 1}, {c + 1})"
            ax.text(
                x + 0.5, y + 0.5, label,
                ha='center', va='center',
                fontsize=font_size, fontweight='bold', color='#111111'
            )

    # Set axis limits tightly around the grid and keep cells square
    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')  # Hide standard plot axes

    plt.title('Domain Partitions Structure (Layer, Part)', fontsize=16, fontweight='bold', pad=12)
    plt.tight_layout(pad=3.0)
    plt.show()




def draw_color_grid(id_array, denominations=None):
    """Figure 2: Color-coded grid based on integer IDs with a denomination legend."""
    rows, cols = id_array.shape
    unique_ids = np.unique(id_array)
    num_ids = len(unique_ids)

    # Pick distinct, readable colors for each unique ID
    base_cmap = plt.get_cmap('tab20' if num_ids <= 20 else 'hsv')
    colors = [base_cmap(i / max(1, num_ids - 1)) if num_ids > 1 else base_cmap(0) for i in range(num_ids)]
    id_to_color = dict(zip(unique_ids, colors))

    cell_size = 1.2
    fig, ax = plt.subplots(figsize=(cols * cell_size * 2.5, rows * cell_size))
    fig.canvas.manager.set_window_title("Figure 2: Color-Coded ID Evaluation")
    
    font_size = max(7, min(14, int(55 / max(rows, cols))))

    for r in range(rows):
        for c in range(cols):
            x = c
            y = rows - 1 - r
            cell_id = id_array[r, c]
            
            rect = patches.Rectangle(
                (x, y), 1, 1,
                facecolor=id_to_color[cell_id],
                edgecolor='#1A1A1A',
                linewidth=2.5
            )
            ax.add_patch(rect)
            
            # Display the integer ID inside the box for cross-checking
            ax.text(
                x + 0.5, y + 0.5, str(cell_id),
                ha='center', va='center',
                fontsize=font_size, fontweight='bold', color='#111111'
            )

    # Build Legend patches mapping each ID color to its denomination name
    legend_handles = []

    denominations = {}
    print("\n--- Assign Denomination Labels (press Enter to keep default) ---")
    for uid in unique_ids:
        name = input(f"Denomination name for ID {uid}: ").strip()
        if name:
            denominations[uid] = name

    for uid in unique_ids:
        label_text =  f"Sub-Domain {uid}: {denominations[uid]}" if (denominations and uid in denominations) else f"Sub-Domain {uid}"
        patch = patches.Patch(facecolor=id_to_color[uid], edgecolor='#1A1A1A', linewidth=1.5, label=label_text)
        legend_handles.append(patch)

    ax.legend(
        handles=legend_handles,
        title="Denomination",
        title_fontsize=11,
        fontsize=10,
        loc='center left',
        bbox_to_anchor=(1.03, 0.5),
        frameon=True,
        edgecolor='#1A1A1A'
    )

    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')
    plt.title("Box Identification & Color Evaluation", fontsize=16, fontweight='bold', pad=12)
    plt.tight_layout(pad=3.0)
    plt.show()