import pandas as pd
import random

data = []

for i in range(1000):

    area = random.randint(500, 5000)
    distance = random.randint(0, 100)
    bhk = random.randint(1, 5)

    # Location logic
    if distance <= 10:
        location = "City"
        rate = random.uniform(0.005, 0.007)
    elif distance <= 30:
        location = "Suburban"
        rate = random.uniform(0.0035, 0.005)
    else:
        location = "Village"
        rate = random.uniform(0.002, 0.0035)

    # BHK effect
    bhk_factor = 1 + (bhk * 0.1)

    price = area * rate * bhk_factor

    data.append([area, distance, bhk, location, round(price, 2)])

df = pd.DataFrame(data, columns=["area", "distance", "bhk", "location", "price"])
df.to_csv("house_data_1000.csv", index=False)

print("✅ Dataset generated successfully!")
