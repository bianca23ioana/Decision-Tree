import math
from collections import Counter

def calculate_entropy(data, target_index=-1):
    if not data:
        return 0.0

    # numar aparitiile fiecarei clase
    class_counts = Counter(
        row[target_index] for row in data
    )

    total_records = len(data)

    entropy = 0.0

    for count in class_counts.values():

        probability = count / total_records

        entropy -= probability * math.log2(probability)

    return entropy
