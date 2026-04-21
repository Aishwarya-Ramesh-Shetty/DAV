import matplotlib.pyplot as plt


# Sample car data
cars = ['Toyota', 'BMW', 'Ford', 'Tesla', 'Hyundai']
sales = [25, 15, 20, 18, 22]


plt.pie(sales, labels=cars, autopct='%1.1f%%', startangle=90)


plt.title("Car Sales Distribution")


plt.show()
