from arff_reader import load_arff
from arff_reader import load_arff_with_types
from preprocessing import discretize_numeric_attributes, split_dataset, save_dataset
import os
from decision_tree import calculate_entropy, calculate_information_gain, select_best_attribute, build_tree, predict, calculate_accuracy
from pprint import pprint

weather_attributes, weather_data = load_arff("datasets/weather.nominal.arff")

soybean_attributes, soybean_data = load_arff("datasets/soybean_modify.arff")

os.makedirs("datasets/processed", exist_ok=True)

def display_dataset_info(name, attributes, data):

    print("\n" + "=" * 50)
    print("DATASET:", name)
    print("=" * 50)

    print("\nNumber of attributes:", len(attributes))
    print("Number of records:", len(data))

    print("\nAttributes:")
    for attribute in attributes:
        print("-", attribute)

    print("\nFirst 5 records:")
    for row in data[:5]:
        print(row)

    print("\nLast attribute (target class):", attributes[-1])

    weather_attributes, weather_types, weather_data = load_arff_with_types(
        "datasets/weather.nominal.arff"
    )

    soybean_attributes, soybean_types, soybean_data = load_arff_with_types(
        "datasets/soybean_modify.arff"
    )

    weather_processed_data, weather_numeric_attributes = (
        discretize_numeric_attributes(
            weather_attributes,
            weather_types,
            weather_data
        )
    )

    soybean_processed_data, soybean_numeric_attributes = (
        discretize_numeric_attributes(
            soybean_attributes,
            soybean_types,
            soybean_data
        )
    )

    print("\n========== DISCRETIZATION RESULTS ==========")

    print("\nWEATHER:")
    print("Numeric attributes:", weather_numeric_attributes)
    print("Original first row:", weather_data[0])
    print("Processed first row:", weather_processed_data[0])

    print("\nSOYBEAN:")
    print("Numeric attributes:", soybean_numeric_attributes)
    print("Original first row:", soybean_data[0])
    print("Processed first row:", soybean_processed_data[0])

    weather_train, weather_test = split_dataset(
        weather_processed_data
    )

    save_dataset(
        "datasets/processed/weather_training.csv",
        weather_attributes,
        weather_train
    )

    save_dataset(
        "datasets/processed/weather_testing.csv",
        weather_attributes,
        weather_test
    )

    soybean_train, soybean_test = split_dataset(
        soybean_processed_data
    )

    save_dataset(
        "datasets/processed/soybean_training.csv",
        soybean_attributes,
        soybean_train
    )

    save_dataset(
        "datasets/processed/soybean_testing.csv",
        soybean_attributes,
        soybean_test
    )

    print("\n========== DATASET SPLITTING ==========")

    print("\nWEATHER")
    print("Total records:", len(weather_data))
    print("Training records:", len(weather_train))
    print("Testing records:", len(weather_test))

    print("\nSOYBEAN")
    print("Total records:", len(soybean_data))
    print("Training records:", len(soybean_train))
    print("Testing records:", len(soybean_test))

    print("\nDatasets saved successfully!")

    print("\n========== ENTROPY TEST ==========")

    weather_entropy = calculate_entropy(weather_train)

    soybean_entropy = calculate_entropy(soybean_train)

    print("Weather training entropy:", weather_entropy)
    print("Soybean training entropy:", soybean_entropy)

    print("\n========== INFORMATION GAIN TEST ==========")

    for index, attribute in enumerate(weather_attributes[:-1]):
        gain = calculate_information_gain(
            weather_train,
            index
        )

        print(attribute, ":", gain)

    print("\n========== BEST ATTRIBUTE TEST ==========")

    weather_feature_indices = list(range(len(weather_attributes) - 1))

    best_index, best_gain = select_best_attribute(
        weather_train,
        weather_feature_indices
    )

    print("Best attribute:", weather_attributes[best_index])
    print("Information Gain:", best_gain)

    print("\n========== DECISION TREE BUILDING ==========")

    weather_feature_indices = list(
        range(len(weather_attributes) - 1)
    )

    weather_tree = build_tree(
        weather_train,
        weather_feature_indices
    )

    pprint(weather_tree)

    print("\n========== PREDICTION TEST ==========")

    # Selectam prima inregistrare din testing set
    sample = weather_test[0]

    # Clasa reala
    actual_class = sample[-1]

    # Clasa prezisa
    predicted_class = predict(weather_tree, sample)

    print("Sample:", sample)
    print("Actual class:", actual_class)
    print("Predicted class:", predicted_class)

    print("\n==========  WHEATHER MODEL EVALUATION ==========")

    weather_accuracy = calculate_accuracy(
        weather_tree,
        weather_test
    )

    print("Weather accuracy:", weather_accuracy)
    print("Weather accuracy (%):", weather_accuracy * 100)

    print("\n========== SOYBEAN MODEL EVALUATION ==========")

    # Selectam atributele de intrare
    soybean_feature_indices = list(
        range(len(soybean_attributes) - 1)
    )

    # Construim arborele folosind training set
    soybean_tree = build_tree(
        soybean_train,
        soybean_feature_indices
    )

    # Evaluam arborele folosind testing set
    soybean_accuracy = calculate_accuracy(
        soybean_tree,
        soybean_test
    )

    print("Testing records:", len(soybean_test))
    print("Soybean accuracy:", soybean_accuracy)
    print("Soybean accuracy (%):", soybean_accuracy * 100)


display_dataset_info(
    "Weather",
    weather_attributes,
    weather_data
)

display_dataset_info(
    "Soybean",
    soybean_attributes,
    soybean_data
)
