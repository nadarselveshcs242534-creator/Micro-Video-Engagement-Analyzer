import pandas as pd
import numpy as np

# 1. Load the datasets
comments_df = pd.read_csv('comments.csv')
videos_df = pd.read_csv('videos-stats.csv')

# 2. Clean 'videos_df'
print("Cleaning Video Data...")
videos_df = videos_df.drop(columns=['Unnamed: 0']) # Drop junk column
videos_df = videos_df.dropna(subset=['Views', 'Likes', 'Comments']) # Drop rows with missing stats
videos_df['Published At'] = pd.to_datetime(videos_df['Published At']) # Convert to datetime
videos_df['Title Length'] = videos_df['Title'].apply(lambda x: len(str(x).split())) # Feature Engineering

# 3. Clean 'comments_df'
print("Cleaning Comments Data...")
comments_df = comments_df.drop(columns=['Unnamed: 0']) # Drop junk column
comments_df = comments_df.dropna(subset=['Comment']) # Drop empty comments

# 4. Merge Datasets (Optional, but good for holistic analysis)
# We merge them on 'Video ID' so we know which video each comment belongs to
master_df = pd.merge(comments_df, videos_df, on='Video ID', how='inner', suffixes=('_comment', '_video'))

print("\n--- Data Wrangling Complete ---")
print(f"Total Master Records: {len(master_df)}")
print("Categories we can classify:", videos_df['Keyword'].unique())

# Save the cleaned datasets for the ML Models
videos_df.to_csv('cleaned_videos.csv', index=False)
comments_df.to_csv('cleaned_comments.csv', index=False)
master_df.to_csv('master_dataset.csv', index=False)
print("Cleaned files saved successfully!")
