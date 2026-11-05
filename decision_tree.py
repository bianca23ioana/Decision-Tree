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


def build_tree(data, attribute_indices, target_index=-1):

    if not data:
        return None

    # numar aparitiile fiecarei clase
    class_counts = Counter(
        row[target_index] for row in data
    )

    # verific daca toate inregistrarile au aceeasi clasa
    if len(class_counts) == 1:

        return {
            "type": "leaf",
            "class": next(iter(class_counts))
        }

    # determin clasa majoritara
    majority_class = class_counts.most_common(1)[0][0]

    # verific daca mai am atribute disponibile
    if not attribute_indices:

        return {
            "type": "leaf",
            "class": majority_class
        }

    # selectez cel mai bun atribut
    best_attribute_index, best_gain = select_best_attribute(
        data,
        attribute_indices,
        target_index
    )

    # verific daca mai pot obtine o imbunatatire
    if best_attribute_index is None or best_gain <= 0:

        return {
            "type": "leaf",
            "class": majority_class
        }

    # grupez inregistrarile dupa valorile atributului ales
    groups = {}

    for row in data:

        attribute_value = row[best_attribute_index]

        if attribute_value not in groups:
            groups[attribute_value] = []

        groups[attribute_value].append(row)

    # elimin atributul deja utilizat
    remaining_attributes = [
        index for index in attribute_indices
        if index != best_attribute_index
    ]

    # construiesc recursiv ramurile arborelui
    branches = {}

    for attribute_value, group in groups.items():

        branches[attribute_value] = build_tree(
            group,
            remaining_attributes,
            target_index
        )

    # returnez nodul curent
    return {
        "type": "node",
        "attribute": best_attribute_index,
        "branches": branches,
        "default": majority_class
    }


def predict(tree, sample):
    if tree["type"] == "leaf":
        return tree["class"]

    # obtin indexul atributului din nodul curent
    attribute_index = tree["attribute"]

    # citesc valoarea atributului din inregistrare
    attribute_value = sample[attribute_index]

    # verific daca exista o ramura pentru valoarea respectiva
    if attribute_value in tree["branches"]:

        # continui parcurgerea arborelui
        return predict(
            tree["branches"][attribute_value],
            sample
        )

    # daca valoarea nu exista, returnez clasa majoritara
    return tree["default"]


def calculate_accuracy(tree, testing_data, target_index=-1):

    if not testing_data:
        return 0.0

    correct_predictions = 0

    # clasific fiecare inregistrare din testing set
    for sample in testing_data:

        # extrag clasa reala
        actual_class = sample[target_index]

        # determin clasa prezisa de arbore
        predicted_class = predict(tree, sample)

        # verific daca predictia este corecta
        if predicted_class == actual_class:
            correct_predictions += 1

    # calculez accuracy
    accuracy = correct_predictions / len(testing_data)

    return accuracy




