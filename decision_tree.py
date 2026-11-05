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


def calculate_information_gain(data, attribute_index, target_index=-1):

    if not data:
        return 0.0

    # entropy pentru setul initial
    parent_entropy = calculate_entropy(data, target_index)

    groups = {}

    for row in data:

        attribute_value = row[attribute_index]

        if attribute_value not in groups:
            groups[attribute_value] = []

        groups[attribute_value].append(row)

    # entropy ponderata
    weighted_entropy = 0.0

    for group in groups.values():

        weight = len(group) / len(data)

        group_entropy = calculate_entropy(group, target_index)

        weighted_entropy += weight * group_entropy

    # Information Gain
    information_gain = parent_entropy - weighted_entropy

    return information_gain


def select_best_attribute(data, attribute_indices, target_index=-1):

    best_attribute_index = None
    best_gain = -1

    for attribute_index in attribute_indices:

        gain = calculate_information_gain(
            data,
            attribute_index,
            target_index
        )

        if gain > best_gain:

            best_gain = gain
            best_attribute_index = attribute_index

    return best_attribute_index, best_gain

