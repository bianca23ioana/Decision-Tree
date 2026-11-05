import random
import csv

def discretize_numeric_attributes(attributes, attribute_types, data, target_index=-1):
    # lucrez pe copii
    processed_data = [row.copy() for row in data]

    numeric_attributes = []

    # clasa tinta
    target_index = target_index % len(attributes)

    # Parcurgem toate atributele
    for column_index, attribute_type in enumerate(attribute_types):

        if column_index == target_index:
            continue

        if attribute_type != 'numeric':
            continue

        numeric_attributes.append(attributes[column_index])

        numeric_values = []

        for row in processed_data:
            value = row[column_index].strip()
            if value == '?':
                continue

            try:
                numeric_values.append(float(value))

            except ValueError:
                raise ValueError(
                    f"Invalid numeric value '{value}' "
                    f"in attribute '{attributes[column_index]}'"
                )

        if not numeric_values:
            continue

        minimum = min(numeric_values)
        maximum = max(numeric_values)

        if minimum == maximum:

            for row in processed_data:
                if row[column_index] != '?':
                    row[column_index] = 'low'

        else:

            interval = (maximum - minimum) / 3

            boundary_1 = minimum + interval
            boundary_2 = minimum + 2 * interval

            # tranform valorile numerice in categorii
            for row in processed_data:
                value = row[column_index].strip()

                if value == '?':
                    continue

                value = float(value)

                if value < boundary_1:
                    row[column_index] = 'low'

                elif value < boundary_2:
                    row[column_index] = 'medium'

                else:
                    row[column_index] = 'high'

    return processed_data, numeric_attributes


def split_dataset(data, train_ratio=0.7, seed=42):

    random_generator = random.Random(seed)

    # grupez inregistrarile dupa clasa tinta
    grouped_data = {}

    for row in data:

        target_class = row[-1]

        if target_class not in grouped_data:
            grouped_data[target_class] = []

        grouped_data[target_class].append(row)

    training_set = []
    testing_set = []

    for group in grouped_data.values():
        random_generator.shuffle(group)

        if len(group) == 1:
            train_size = 1

        else:
            train_size = round(len(group) * train_ratio)

            train_size = max(1, min(len(group) - 1, train_size))

        training_set.extend(group[:train_size])
        testing_set.extend(group[train_size:])

    random_generator.shuffle(training_set)
    random_generator.shuffle(testing_set)

    return training_set, testing_set


def save_dataset(file_path, attributes, data):

    with open(file_path, 'w', newline='', encoding='utf-8') as f:

        writer = csv.writer(f)

        writer.writerow(attributes)
        writer.writerows(data)

