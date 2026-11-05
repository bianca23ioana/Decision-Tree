from arff_reader import load_arff
from arff_reader import load_arff_with_types
from preprocessing import discretize_numeric_attributes, split_dataset, save_dataset
import os
from decision_tree import calculate_entropy, calculate_information_gain, select_best_attribute, build_tree, predict, calculate_accuracy
from tree_visualization import visualize_tree

weather_attributes, weather_data = load_arff("datasets/weather.nominal.arff")

soybean_attributes, soybean_data = load_arff("datasets/soybean_modify.arff")

os.makedirs("datasets/processed", exist_ok=True)

def run_experiment(dataset_name, file_path):

    print("\n" + "=" * 50)
    print("DATASET:", dataset_name)
    print("=" * 50)

    # 1. LOAD DATASET
    attributes, attribute_types, data = load_arff_with_types(
        file_path
    )

    print("\nNumber of attributes:", len(attributes))
    print("Number of records:", len(data))
    print("Target class:", attributes[-1])

    # 2. PREPROCESSING - DISCRETIZATION
    processed_data, numeric_attributes = discretize_numeric_attributes(
        attributes,
        attribute_types,
        data
    )

    if numeric_attributes:
        print("\nNumeric attributes discretized:")

        for attribute in numeric_attributes:
            print("-", attribute)

    else:
        print("\nNo numeric attributes found.")
        print("All attributes are already nominal.")

    # 3. SPLIT DATASET INTO TRAINING AND TESTING
    training_set, testing_set = split_dataset(
        processed_data,
        train_ratio=0.7,
        seed=42
    )

    print("\nTraining set:", len(training_set), "records")
    print("Testing set:", len(testing_set), "records")

    print(
        "Training percentage:",
        round(len(training_set) / len(data) * 100, 2),
        "%"
    )

    print(
        "Testing percentage:",
        round(len(testing_set) / len(data) * 100, 2),
        "%"
    )

    # 4. SAVE TRAINING AND TESTING FILES
    os.makedirs("datasets/processed", exist_ok=True)

    training_file = (
        f"datasets/processed/{dataset_name.lower()}_training.csv"
    )

    testing_file = (
        f"datasets/processed/{dataset_name.lower()}_testing.csv"
    )

    save_dataset(
        training_file,
        attributes,
        training_set
    )

    save_dataset(
        testing_file,
        attributes,
        testing_set
    )

    print("\nTraining file saved:", training_file)
    print("Testing file saved:", testing_file)

    # 5. TRAINING - BUILD DECISION TREE
    feature_indices = list(range(len(attributes) - 1))

    decision_tree = build_tree(
        training_set,
        feature_indices
    )

    print("\nDecision tree successfully built.")

    if decision_tree["type"] == "node":
        root_index = decision_tree["attribute"]
        print("Root attribute:", attributes[root_index])

    else:
        print("Root is a leaf:", decision_tree["class"])

    # 5.1 VISUALIZE DECISION TREE

    png_path, svg_path = visualize_tree(
        decision_tree,
        attributes,
        file_name=f"{dataset_name.lower()}_tree"
    )

    print("\nDecision tree visualization saved:")
    print("PNG:", png_path)
    print("SVG:", svg_path)

    # 6. TESTING AND EVALUATION
    accuracy = calculate_accuracy(
        decision_tree,
        testing_set
    )

    correct_predictions = round(
        accuracy * len(testing_set)
    )

    print("\n========== MODEL EVALUATION ==========")

    print("Testing records:", len(testing_set))

    print(
        "Correct predictions:",
        correct_predictions,
        "/",
        len(testing_set)
    )

    print("Accuracy:", round(accuracy, 6))
    print("Accuracy (%):", round(accuracy * 100, 2), "%")

    return decision_tree, accuracy


# MAIN PROGRAM

if __name__ == "__main__":

    # WEATHER DATASET
    weather_tree, weather_accuracy = run_experiment(
        "Weather",
        "datasets/weather.nominal.arff"
    )

    # SOYBEAN DATASET
    soybean_tree, soybean_accuracy = run_experiment(
        "Soybean",
        "datasets/soybean_modify.arff"
    )
