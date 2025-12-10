import pandas as pd
import matplotlib.pyplot as plt

# 1. Read the CSV file generated
try:
    df = pd.read_csv('results.csv')
    
    # 2. Plotting
    plt.figure(figsize=(10, 6))
    
    # Plot Volunteers vs Time
    plt.plot(df['Volunteers'], df['Time(ms)'], 
             marker='o', linestyle='-', color='#2b579a', linewidth=2, label='Edmonds-Karp')
    
    # Formatting
    plt.title('Algorithm Performance Analysis', fontsize=16)
    plt.xlabel('Input Size (Number of Volunteers)', fontsize=14)
    plt.ylabel('Execution Time (ms)', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    
    # Save the plot for your report
    plt.savefig('experimental_results_graph.png')
    plt.show()
    
    print("Graph saved as 'experimental_results_graph.png'")

except FileNotFoundError:
    print("Error: 'results.csv' not found. Make sure to run the Java program first.")