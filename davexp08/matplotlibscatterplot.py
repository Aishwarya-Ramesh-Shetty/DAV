import matplotlib.pyplot as plt


# Sample dataset (Hours studied vs Marks scored)
hours = [1, 2, 3, 4, 5, 6, 7, 8]
marks = [35, 40, 50, 55, 65, 70, 75, 85]


plt.scatter(hours, marks, color='blue', marker='o')


plt.title("Scatter Plot: Study Hours vs Marks")
plt.xlabel("Hours Studied")
plt.ylabel("Marks Scored")


plt.grid(True)
plt.show()
