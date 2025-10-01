from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import string
from fuzzywuzzy import fuzz

app = Flask(__name__)

df = pd.read_csv('dataset/1662574418893344.csv')
ratings_df = pd.read_csv('dataset/ratings.csv')

# Precompute average rating and count per Food_ID
ratings_agg = ratings_df.groupby('Food_ID')['Rating'].agg(['mean', 'count']).reset_index()
food_id_to_rating = {
    int(row['Food_ID']): {
        'mean': float(row['mean']),
        'count': int(row['count'])
    }
    for _, row in ratings_agg.iterrows()
}

# Cuisine-level fallback ratings using averages across rated dishes per cuisine
ratings_with_cuisine = pd.merge(
    df[['Food_ID', 'C_Type']], ratings_agg, on='Food_ID', how='left'
)
cuisine_groups = ratings_with_cuisine.dropna(subset=['mean']).groupby('C_Type')
cuisine_rating_fallback = {
    c_type: {
        'mean': float(group['mean'].mean()),
        'count': int(group['count'].sum())
    }
    for c_type, group in cuisine_groups
}

# Cleaning of description
def cleaning(text):
    text = "".join([char for char in text if char not in string.punctuation])
    return text

df['Describe'] = df['Describe'].apply(cleaning)

food_features = ['C_Type','Veg_Non', 'Describe']

def features_column(x):
    return x['C_Type'] + " " + x['Veg_Non'] + " " + x['Describe']

# Column with all the features to dataframe df
df['features'] = df.apply(features_column, axis=1)

# Content-based filtering using advanced features
vect2 = TfidfVectorizer(stop_words='english')
vect_X = vect2.fit_transform(df['features'])
cosine_similarity2 = cosine_similarity(vect_X, vect_X)

food_items = pd.Series(df.index, index=df['Name']).drop_duplicates()


#--------------------------------------------------------

def find_similar_dish(title):
    # If the dish is in the dataframe, return its index
    if title in food_items:
        print("Found the same one")
        return food_items[title]
    else:
        # Use fuzzy matching to find a similar dish
        print("Fuzzy matching")
        matches = []
        for dish_name in food_items.index:
            ratio = fuzz.ratio(title.lower(), dish_name.lower())
            if ratio >= 50:  # Adjust the threshold as needed
                matches.append((dish_name, ratio))
        # Sort matches by similarity ratio
        matches = sorted(matches, key=lambda x: x[1], reverse=True)
        if matches:
            print(f"Similar dish found: {matches[0][0]}")
            return food_items[matches[0][0]]  # Return the index of the most similar dish
        else:
            print("No similar dish found")
            return "No similar dish found"

def food_recommendations_advanced(title):
    print("IN")
    try:
        # Attempt to find the given dish or a similar one
        print("Input:", title)
        food_index = find_similar_dish(title)
        if food_index == "No similar dish found":
            return ("No similar dish found")
        if food_index is not None:
            similarity_scores = list(enumerate(cosine_similarity2[food_index]))
            similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
            most_recommended_scores = similarity_scores[1:6]
            most_recommended_dishes = [df['Name'].iloc[i[0]] for i in most_recommended_scores]
            print(most_recommended_dishes)
            return most_recommended_dishes
        else:
            print("No recommendations available")
            return []
    except Exception as e:
        print("Error:")
        return []

# Example usage:
# recommendations = food_recommendations_advanced("Chicken Tikka")  # Replace with any dish name



#--------------------------------------------------------




#CODE
# # Content-based recommendation function based on advanced features
# def food_recommendations_advanced(title):
#     print("IN")
#     try:
#         food_index = food_items[title]
#         similarity_scores = list(enumerate(cosine_similarity2[food_index]))
#         similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
#         most_recommended_scores = similarity_scores[1:6]
#         most_recommended_dishes = [df['Name'].iloc[i[0]] for i in most_recommended_scores]
#         print(most_recommended_dishes)
#     except:
#         print("Dish not found")
#         print(title)
#         return 0
#     return most_recommended_dishes


# Route for the home page
@app.route('/')
def home():
    return render_template('index.html')

# Route for handling the form submission and returning recommended dishes
@app.route('/recommend', methods=['POST'])
def recommend():
    data = request.json
    dish_name = data['name'].lower()
    recommended_dishes = food_recommendations_advanced(dish_name)

    enriched = []
    for name in recommended_dishes:
        # Find matching row for this name
        match_rows = df[df['Name'].str.lower() == name.lower()]
        rating_value = None
        rating_count = 0
        if not match_rows.empty:
            row = match_rows.iloc[0]
            try:
                food_id = int(row['Food_ID']) if 'Food_ID' in row else None
            except Exception:
                food_id = None
            if food_id is not None and food_id in food_id_to_rating:
                rating_value = round(food_id_to_rating[food_id]['mean'], 1)
                rating_count = int(food_id_to_rating[food_id]['count'])
            else:
                # Fallback to cuisine average if available
                c_type = row.get('C_Type', None)
                fallback = cuisine_rating_fallback.get(c_type) if c_type is not None else None
                if fallback and fallback['mean'] is not None:
                    rating_value = round(fallback['mean'], 1)
                    rating_count = int(fallback['count'])
        enriched.append({
            'name': name,
            'rating': rating_value,
            'rating_count': rating_count
        })

    return jsonify({'recommended_dishes': enriched})

# Endpoint to get dishes by cuisine (C_Type)
@app.route('/cuisine', methods=['GET'])
def by_cuisine():
    cuisine = request.args.get('type', default='', type=str)
    if not cuisine:
        return jsonify({'error': 'type is required'}), 400
    matches = df[df['C_Type'].str.lower() == cuisine.lower()]
    results = []
    for _, row in matches.iterrows():
        try:
            food_id = int(row['Food_ID']) if 'Food_ID' in row else None
        except Exception:
            food_id = None
        rating_value = None
        rating_count = 0
        if food_id is not None and food_id in food_id_to_rating:
            rating_value = round(food_id_to_rating[food_id]['mean'], 1)
            rating_count = int(food_id_to_rating[food_id]['count'])
        else:
            # Fallback to cuisine average if available
            c_type = row.get('C_Type', None)
            fallback = cuisine_rating_fallback.get(c_type) if c_type is not None else None
            if fallback and fallback['mean'] is not None:
                rating_value = round(fallback['mean'], 1)
                rating_count = int(fallback['count'])
        results.append({
            'name': row['Name'],
            'rating': rating_value,
            'rating_count': rating_count
        })
    return jsonify({'dishes': results})

# Endpoint to list cuisines that have ratings (direct or via fallback aggregation)
@app.route('/cuisines', methods=['GET'])
def cuisines_with_ratings():
    cuisines = [c for c, stats in cuisine_rating_fallback.items() if stats and stats.get('mean') is not None]
    cuisines = sorted(cuisines)
    return jsonify({'cuisines': cuisines})

# Endpoint to get dish details by name
@app.route('/dish', methods=['GET'])
def dish_details():
    name = request.args.get('name', default='', type=str)
    if not name:
        return jsonify({'error': 'name is required'}), 400

    # Try exact match first (case-insensitive)
    matches = df[df['Name'].str.lower() == name.lower()]
    if matches.empty:
        # Try fuzzy match on names if exact not found
        best_ratio = -1
        best_row = None
        for _, row in df.iterrows():
            ratio = fuzz.ratio(name.lower(), row['Name'].lower())
            if ratio > best_ratio:
                best_ratio = ratio
                best_row = row
        if best_row is None:
            return jsonify({'error': 'dish not found'}), 404
        row = best_row
    else:
        row = matches.iloc[0]

    details = {
        'Name': row['Name'],
        'C_Type': row.get('C_Type', ''),
        'Veg_Non': row.get('Veg_Non', ''),
        'Describe': row.get('Describe', '')
    }
    try:
        food_id = int(row['Food_ID']) if 'Food_ID' in row else None
    except Exception:
        food_id = None
    if food_id is not None and food_id in food_id_to_rating:
        details['Rating'] = round(food_id_to_rating[food_id]['mean'], 1)
        details['RatingCount'] = food_id_to_rating[food_id]['count']
    else:
        # Fallback to cuisine average if available
        c_type = row.get('C_Type', None)
        fallback = cuisine_rating_fallback.get(c_type) if c_type is not None else None
        if fallback and fallback['mean'] is not None:
            details['Rating'] = round(fallback['mean'], 1)
            details['RatingCount'] = fallback['count']
        else:
            details['Rating'] = None
            details['RatingCount'] = 0
    return jsonify(details)

if __name__ == '__main__':
    app.run(debug=True)
