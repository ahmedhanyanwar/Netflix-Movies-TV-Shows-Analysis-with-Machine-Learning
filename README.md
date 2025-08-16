# Netflix Movies & TV Shows Analysis with Machine Learning

[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)]

---

## **Project Overview**

This repository presents a **comprehensive analysis of the Netflix Movies & TV Shows dataset**, including **data cleaning**, **preprocessing**, **exploratory data analysis (EDA)**, and **visualization**.  
The project aims to extract meaningful insights from the dataset and prepare it for **machine learning tasks**, such as predicting audience ratings categorized into: `Adults`, `Kids/Teens`, `Teens`, and `Kids`.

The workflow demonstrates careful handling of missing data, multi-value columns, and categorical/numeric transformations, making the dataset ready for **predictive modeling**, **reporting**, or **recommendation systems**.

---

## **Table of Contents**

1. [Dataset Description](#dataset-description)  
2. [Data Cleaning & Preprocessing](#data-cleaning--preprocessing)  
3. [Exploratory Data Analysis (EDA)](#exploratory-data-analysis-eda)  
4. [Data Preparation for Modeling](#data-preparation-for-modeling)  
5. [Results & Metrics](#results--metrics)  
6. [Key Insights](#key-insights)  
7. [Usage](#usage)  
8. [Tools & Libraries](#tools--libraries)  
9. [Future Work](#future-work)  
10. [Contributing](#contributing)  
11. [License](#license)  
12. [Acknowledgments](#acknowledgments)

---

## **Dataset Description**

- **Source:** [Netflix Movies & TV Shows Dataset (Google Drive)](https://drive.google.com/file/d/1g-dVB0ymjL1UQ2WSQslZnQLh917bENXF/view)  
- **Format:** CSV  
- **Features:**  
  `['show_id', 'type', 'title', 'director', 'cast', 'country', 'date_added', 'release_year', 'rating', 'duration', 'listed_in', 'description']`  
- **Details:**  
  - Contains both **Movies** and **TV Shows** with attributes such as title, type, description, cast, director, country, date added, release year, rating, duration, and genres (`listed_in`).  
  - Some columns have missing values (`cast`, `director`, `country`, `date_added`) or multi-value entries (`cast`, `director`, `country`, `listed_in`).  
- **Preprocessing Highlights:**  
  - Converted multi-value columns into list columns (`cast_list`, `director_list`, `country_list`, `genre_list`)  
  - Created flags for missing values (`cast_missing`, `country_missing`)  
  - Missing `country` values filled using the most frequent country per director; secondary fill using actors in `cast_list`  
  - Duration parsed into numeric features: `movie_mins` (for movies) and `tv_show_seasons` (for TV shows)  
  - `date_added` cleaned and converted to datetime  
  - Description length (`description_len`) calculated after removing spaces  

---

## **Data Cleaning & Preprocessing**

### 1. Multi-value Columns
```python
df['cast_list'] = df['cast'].fillna('').apply(lambda x: [c.strip() for c in x.split(', ')] if x else [])
df['director_list'] = df['director'].fillna('').apply(lambda x: [d.strip() for d in x.split(', ')] if x else [])
df['country_list'] = df['country'].fillna('').apply(lambda x: [c.strip() for c in x.split(', ')] if x else [])
df['genre_list'] = df['listed_in'].fillna('').apply(lambda x: [g.strip() for g in x.split(', ')] if x else [])
```

### 2. Handling Missing Values
- Created flags for missing `cast` and `country`.  
- Filled missing `country` values using:  
  - Most frequent country per director (`director_country_map`)  
  - Secondary fill using actors in `cast` (`actor_country_map`)  
- Left factual fields like `director` or `cast` as `"Unknown"` when necessary.

### 3. Duration Parsing
```python
df.loc[df["type"] == "Movie", 'movie_mins'] = pd.to_numeric(
    df.loc[df["type"] == "Movie", 'duration'].str.extract(r'(\d+)')[0]
)
df.loc[df["type"] == "TV Show", 'tv_show_seasons'] = pd.to_numeric(
    df.loc[df["type"] == "TV Show", 'duration'].str.extract(r'(\d+)')[0]
)
```

### 4. Description Length
```python
df["description_len"] = df["description"].replace({" ": ""}, regex=True).apply(len)
```

### 5. Date Handling
```python
df['date_added'] = pd.to_datetime(df['date_added'].str.strip(), errors='coerce')
```

---

## **Exploratory Data Analysis (EDA)**

- **Frequency Analysis:** Top actors, directors, countries, and genres identified  
- **Visualizations:**  
  - Bar charts for top actors, directors, countries, and genres  
  - Pie charts for missing vs non-missing country  
  - Stacked bar charts for audience ratings by country and release year  
  - Horizontal charts for longest/shortest movies and TV shows  
- **Year-based Filtering:** Trends visualized for recent years  

---

## **Data Preparation for Modeling**

- Multi-value fields ready for one-hot encoding or embeddings  
- Numeric features extracted (duration, description length)  
- Categorical features cleaned and standardized  
- Dataset fully structured, enriched, and **ready for ML models**  

---

## **Results & Metrics**

- **Top 10 Actors:** Anupam Kher (43), Shah Rukh Khan (35), Julie Tejwani (33), Naseeruddin Shah (32), Takahiro Sakurai (32), Rupa Bhimani (31), Akshay Kumar (30), Om Puri (30), Yuki Kaji (29), Amitabh Bachchan (28)  
- **Top 10 Directors:** Rajiv Chilaka (22), Jan Suter (21), Raúl Campos (19), Suhas Kadav (16), Marcus Raboy (16), Jay Karas (15), Cathy Garcia-Molina (13), Youssef Chahine (12), Martin Scorsese (12), Jay Chapman (12)  
- **Top 10 Countries:** United States (3840), India (1154), United Kingdom (828), Canada (457), France (411), Japan (357), South Korea (253), Spain (246), Germany (231), Mexico (181)  
- **Oldest Release Year:** 1925 – *Pioneers: First Women Filmmakers*  
- **Newest Release Year:** 2021 – multiple titles  
- **Top Genres:** International Movies (2752), Dramas (2426), Comedies (1674), International TV Shows (1349), Documentaries (869)  
- **Shortest Movie:** *Silent* – 3 mins  
- **Longest Movie:** *Black Mirror: Bandersnatch* – 312 mins  
- **Longest TV Show:** *Grey's Anatomy* – 17 seasons  
- **Average Description Length:** 24 words  

---

## **Key Insights**

- Clear dominance of U.S. and Indian productions  
- India has more teen-rated titles than adult-rated  
- Missing values handled with cross-column inference  
- Dataset primed for ML-based rating predictions  

---

## **Usage**

1. Clone the repository  
```bash
git clone https://github.com/yourusername/netflix-movies-tv-analysis-ml.git
```
2. Install dependencies  
```bash
pip install -r requirements.txt
```
3. Load the dataset and explore analyses in Jupyter Notebook  
[Netflix Movies & TV Shows Dataset (Google Drive)](https://drive.google.com/file/d/1g-dVB0ymjL1UQ2WSQslZnQLh917bENXF/view) 

---

## **Tools & Libraries**

- Python 3.x  
- Pandas  
- NumPy  
- Plotly  
- Jupyter Notebook  

---

## **Future Work**

- Build a **machine learning model** to predict audience ratings  
- Apply **NLP techniques** on descriptions for genre classification  
- Implement **recommendation systems** based on similarity metrics  
- Explore **deep learning** embeddings for actors/directors metadata  

---

## **Contributing**

Contributions welcome! Open an issue or submit a pull request to improve analyses, visualizations, or extend the dataset.  

---

## **License**

This project is licensed under the MIT License – see [LICENSE](LICENSE.txt) for details.  

---

## **Acknowledgments**

- Netflix for dataset  
- Plotly for visualization tools  
- Inspiration from open-source data science projects  
