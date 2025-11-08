import matplotlib.pyplot as plt
import numpy as np

# Performance values (edit if needed)
models = ['Without FH_score', 'With FH_score']
accuracy = [0.54, 0.58]
auc = [0.51, 0.56]

x = np.arange(len(models))
width = 0.35  # bar width

fig, ax = plt.subplots(figsize=(8,5))
bar1 = ax.bar(x - width/2, accuracy, width, label='Accuracy')
bar2 = ax.bar(x + width/2, auc, width, label='AUC')

ax.set_xlabel('Model Versions', fontsize=12)
ax.set_ylabel('Performance Score', fontsize=12)
ax.set_title('Comparison of Model Performance With and Without FH_score', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend()

# Add values on top of bars
for bar in bar1 + bar2:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
            f'{height:.2f}', ha='center', va='bottom')

plt.tight_layout()
plt.savefig("figure2_model_comparison.png", dpi=300)
plt.show()
