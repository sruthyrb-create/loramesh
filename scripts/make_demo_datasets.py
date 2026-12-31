"""
Create two small synthetic datasets for real-model LoRA adapters:

  json-extract : sentence about a person      -> JSON {"name","age","job","city"}
  sql          : question about an employees table -> one SQL query

Every example uses the same prompt format, so base vs adapter can be compared on identical inputs:
    ### Input: <input>
    ### Output: <output><eos>

Test sets use names/cities/values NOT seen in training, so accuracy measures generalization, not memorization.

    python scripts/make_demo_datasets.py          # writes data/{json_extract,sql}_{train,test}.jsonl
"""
import json
import os
import random

NAMES_TRAIN = ["Priya", "Arjun", "Maria", "John", "Wei", "Fatima", "Carlos", "Aisha", "Liam", "Sofia", "Kenji", "Olivia",
               "Ravi", "Emma", "Noah", "Zara", "Lucas", "Mei", "Omar", "Hannah", "Diego", "Ananya", "Ethan", "Leila",
               "Mateo", "Chloe", "Yusuf", "Grace", "Ivan", "Nina", "Samuel", "Asha", "Felix", "Ruby", "Hiro", "Clara"]
NAMES_TEST = ["Meera", "Tomas", "Elena", "Kwame", "Ingrid", "Rahul", "Beatriz", "Jonas", "Amara", "Viktor"]
CITIES_TRAIN = ["Austin", "Chennai", "Berlin", "Toronto", "Lagos", "Tokyo", "Madrid", "Seattle", "Mumbai", "Paris",
                "Sydney", "Cairo", "Denver", "Lisbon", "Nairobi", "Boston", "Seoul", "Dublin", "Lima", "Oslo"]
CITIES_TEST = ["Detroit", "Kyoto", "Accra", "Prague", "Pune", "Quito"]
JOBS_TRAIN = ["nurse", "engineer", "teacher", "chef", "lawyer", "pilot", "designer", "farmer", "pharmacist", "architect",
              "accountant", "journalist", "electrician", "dentist", "librarian", "photographer"]
JOBS_TEST = ["biologist", "carpenter", "translator", "veterinarian"]

PERSON_TEMPLATES = [
    "{name} is a {age}-year-old {job} from {city}.",
    "Meet {name}, {age}, who works as a {job} in {city}.",
    "{name} ({age}) lives in {city} and is a {job}.",
    "At {age}, {name} is working as a {job} in {city}.",
    "Our new {job}, {name}, is {age} years old and based in {city}.",
    "{name}, a {job} aged {age}, recently moved to {city}.",
]

DEPTS_TRAIN = ["Sales", "Engineering", "Marketing", "Finance", "Support", "Legal"]
DEPTS_TEST = ["Research", "Operations"]
SQL_TEMPLATES = [
    ("How many employees work in {dept}?", "SELECT COUNT(*) FROM employees WHERE department = '{dept}';"),
    ("List the names of employees in {city}.", "SELECT name FROM employees WHERE city = '{city}';"),
    ("What is the average salary in the {dept} department?", "SELECT AVG(salary) FROM employees WHERE department = '{dept}';"),
    ("Who earns more than {n} dollars?", "SELECT name FROM employees WHERE salary > {n};"),
    ("Show all employees hired after {y}.", "SELECT * FROM employees WHERE hire_year > {y};"),
    ("What is the highest salary in {city}?", "SELECT MAX(salary) FROM employees WHERE city = '{city}';"),
    ("How many people in {dept} were hired before {y}?",
     "SELECT COUNT(*) FROM employees WHERE department = '{dept}' AND hire_year < {y};"),
]


def fmt(inp, out=None):
    p = f"### Input: {inp}\n### Output:"
    return p if out is None else f"{p} {out}"


def person(rng, names, cities, jobs):
    d = {"name": rng.choice(names), "age": rng.randint(21, 68), "job": rng.choice(jobs), "city": rng.choice(cities)}
    return rng.choice(PERSON_TEMPLATES).format(**d), json.dumps(d)


def sql(rng, depts, cities, years):
    q, a = rng.choice(SQL_TEMPLATES)
    v = {"dept": rng.choice(depts), "city": rng.choice(cities), "n": rng.choice(range(40000, 160001, 5000)),
         "y": rng.choice(years)}
    return q.format(**v), a.format(**v)


def write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{path}: {len(rows)} examples")


def main():
    os.makedirs("data", exist_ok=True)
    rng = random.Random(0)
    tr_years, te_years = list(range(2005, 2019)), list(range(2019, 2025))

    write("data/json_extract_train.jsonl",
          [{"text": fmt(*person(rng, NAMES_TRAIN, CITIES_TRAIN, JOBS_TRAIN))} for _ in range(600)])
    write("data/json_extract_test.jsonl",
          [dict(zip(("prompt", "answer"), (fmt(i), o))) for i, o in
           (person(rng, NAMES_TEST, CITIES_TEST, JOBS_TEST) for _ in range(50))])

    write("data/sql_train.jsonl",
          [{"text": fmt(*sql(rng, DEPTS_TRAIN, CITIES_TRAIN, tr_years))} for _ in range(600)])
    write("data/sql_test.jsonl",
          [dict(zip(("prompt", "answer"), (fmt(i), o))) for i, o in
           (sql(rng, DEPTS_TEST, CITIES_TEST, te_years) for _ in range(50))])
    print("\nexample:", open("data/json_extract_train.jsonl").readline().strip())


if __name__ == "__main__":
    main()
