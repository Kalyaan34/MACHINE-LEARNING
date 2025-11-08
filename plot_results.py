import matplotlib.pyplot as plt

# Model performance values (from your trained model)
accuracy = 0.58
precision = 0.19
recall = 0.43
f1_score = 0.26

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score']
values = [accuracy, precision, recall, f1_score]

plt.figure(figsize=(8,5))
plt.bar(metrics, values)
plt.ylim(0, 1)  # Scale 0 to 1
plt.title('Model Performance Metrics')
plt.ylabel('Score')
plt.xlabel('Metric')

# Add values on top of bars
for i, v in enumerate(values):
    plt.text(i, v + 0.02, f"{v:.2f}", ha='center', fontsize=10)

# Save the figure
plt.savefig("diabetes_model_performance.png", dpi=300, bbox_inches='tight')
plt.show()
