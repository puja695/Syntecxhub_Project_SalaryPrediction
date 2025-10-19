import pandas as pd
import numpy as np

np.random.seed(42)
n = 200
experience = np.round(np.random.uniform(0, 12, n), 1)
test_score = np.round(np.random.uniform(30, 100, n), 1)
degree = np.random.choice(['Bachelors', 'Masters', 'PhD'], size=n, p=[0.6, 0.3, 0.1])

base_salary = 20000 + (experience * 3000) + (test_score * 150)
degree_bonus = np.array([5000 if d=='Masters' else 12000 if d=='PhD' else 0 for d in degree])
salary = (base_salary + degree_bonus + np.random.normal(0, 8000, n)).round(2)

df = pd.DataFrame({
    'experience': experience,
    'test_score': test_score,
    'degree': degree,
    'salary': salary
})
df.to_csv('data/salary_data.csv', index=False)
print("Saved data/salary_data.csv ({} rows)".format(len(df)))
