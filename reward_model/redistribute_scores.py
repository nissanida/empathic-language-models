import pandas as pd
import numpy as np

# Read the Excel file
excel_path = 'manipulated_human_data_low_scores (1).xlsx'
df = pd.read_excel(excel_path)

score_column = 'AI fake score'

# Get scores
scores = df[score_column].copy()

# Filter out NaN values for processing
valid_mask = scores.notna()
valid_scores = scores[valid_mask].copy()

print("Original distribution:")
for i in range(5):
    count = ((valid_scores >= i) & (valid_scores < i+1)).sum()
    print(f"  [{i}-{i+1}): {count}")

# Separate scores into buckets based on current ranges
buckets = {
    0: [],  # [0-1)
    1: [],  # [1-2)
    2: [],  # [2-3)
    3: [],  # [3-4)
    4: []   # [4-5)
}

for idx in valid_scores.index:
    score = valid_scores[idx]
    if 0 <= score < 1:
        buckets[0].append(idx)
    elif 1 <= score < 2:
        buckets[1].append(idx)
    elif 2 <= score < 3:
        buckets[2].append(idx)
    elif 3 <= score < 4:
        buckets[3].append(idx)
    else:
        buckets[4].append(idx)

# Sort each bucket by score value to maintain order
for bucket_key in buckets:
    if buckets[bucket_key]:
        bucket_scores = valid_scores.loc[buckets[bucket_key]]
        sorted_bucket_indices = bucket_scores.sort_values().index
        buckets[bucket_key] = sorted_bucket_indices.tolist()

print("\nOriginal bucket sizes:")
for i in range(5):
    print(f"  [{i}-{i+1}): {len(buckets[i])}")

# Target distribution
target_dist = {
    0: 463,  # [0-1)
    1: 463,  # [1-2)
    2: 463,  # [2-3)
    3: 200,  # [3-4)
    4: 0     # [4-5)
}

# Redistribute scores by moving them upward in order
# [0-1): keep first 463, move rest to [1-2)
keep_0_1 = min(463, len(buckets[0]))
move_0_to_1 = buckets[0][keep_0_1:]

# [1-2): need 463 total = original [1-2) + moved from [0-1)
current_1_2 = len(buckets[1]) + len(move_0_to_1)
if current_1_2 > 463:
    # Move excess to [2-3)
    excess_1_2 = current_1_2 - 463
    # Move the last 'excess_1_2' items from [1-2) to [2-3)
    move_1_to_2 = buckets[1][-excess_1_2:] if excess_1_2 <= len(buckets[1]) else []
    if excess_1_2 > len(buckets[1]):
        # Also need to move some from moved_0_to_1
        remaining_excess = excess_1_2 - len(buckets[1])
        move_1_to_2.extend(move_0_to_1[-remaining_excess:])
        move_0_to_1 = move_0_to_1[:-remaining_excess]
    buckets[1] = buckets[1][:-excess_1_2] if excess_1_2 <= len(buckets[1]) else []
else:
    move_1_to_2 = []

# [2-3): need 463 total = original [2-3) + moved from [1-2)
current_2_3 = len(buckets[2]) + len(move_1_to_2)
if current_2_3 > 463:
    # Move excess to [3-4)
    excess_2_3 = current_2_3 - 463
    # Move the last 'excess_2_3' items from [2-3) to [3-4)
    move_2_to_3 = buckets[2][-excess_2_3:] if excess_2_3 <= len(buckets[2]) else []
    if excess_2_3 > len(buckets[2]):
        # Also need to move some from move_1_to_2
        remaining_excess = excess_2_3 - len(buckets[2])
        move_2_to_3.extend(move_1_to_2[-remaining_excess:])
        move_1_to_2 = move_1_to_2[:-remaining_excess]
    buckets[2] = buckets[2][:-excess_2_3] if excess_2_3 <= len(buckets[2]) else []
else:
    move_2_to_3 = []

# [3-4): need 200 total = original [3-4) + moved from [2-3)
current_3_4 = len(buckets[3]) + len(move_2_to_3)
if current_3_4 > 200:
    # Move excess to [3-4) but clamp (shouldn't happen with our numbers)
    excess_3_4 = current_3_4 - 200
    move_2_to_3 = move_2_to_3[:-excess_3_4] if excess_3_4 <= len(move_2_to_3) else []

# Now assign new scores
new_scores = scores.copy()

# [0-1): keep first 463
for idx in buckets[0][:keep_0_1]:
    base_score = np.random.uniform(0, 1)
    noise = np.random.normal(0, 1)
    new_score = base_score + noise
    new_scores[idx] = max(0.0, min(0.999, new_score))

# [1-2): original [1-2) + moved from [0-1)
all_1_2 = buckets[1] + move_0_to_1
for idx in all_1_2:
    base_score = np.random.uniform(1, 2)
    noise = np.random.normal(0, 1)
    new_score = base_score + noise
    new_scores[idx] = max(1.0, min(1.999, new_score))

# [2-3): original [2-3) + moved from [1-2)
all_2_3 = buckets[2] + move_1_to_2
for idx in all_2_3:
    base_score = np.random.uniform(2, 3)
    noise = np.random.normal(0, 1)
    new_score = base_score + noise
    new_scores[idx] = max(2.0, min(2.999, new_score))

# [3-4): original [3-4) + moved from [2-3)
all_3_4 = buckets[3] + move_2_to_3
for idx in all_3_4:
    base_score = np.random.uniform(3, 4)
    noise = np.random.normal(0, 1)
    new_score = base_score + noise
    new_scores[idx] = max(3.0, min(3.999, new_score))

# [4-5): any remaining (should be 0, but handle just in case)
for idx in buckets[4]:
    base_score = np.random.uniform(3, 4)
    noise = np.random.normal(0, 1)
    new_score = base_score + noise
    new_scores[idx] = max(3.0, min(3.999, new_score))

# Update dataframe
df[score_column] = new_scores

# Verify distribution
print("\nNew distribution:")
new_scores_series = df[score_column].dropna()
for i in range(5):
    count = ((new_scores_series >= i) & (new_scores_series < i+1)).sum()
    print(f"  [{i}-{i+1}): {count}")

print(f"\nNew Score Statistics:")
print(f"  Mean: {new_scores_series.mean():.2f}")
print(f"  Std: {new_scores_series.std():.2f}")
print(f"  Min: {new_scores_series.min():.2f}")
print(f"  Max: {new_scores_series.max():.2f}")

# Save the updated file
df.to_excel(excel_path, index=False)
print(f"\nFile saved to: {excel_path}")
