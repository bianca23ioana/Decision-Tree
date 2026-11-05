
import csv
import re


def load_arff_with_types(file_path):

    attributes = []
    attribute_types = []
    data = []

    reading_data = False

    with open(file_path, 'r', encoding='utf-8') as f:

        for line in f:

            line = line.strip()

            if not line or line.startswith('%'):
                continue

            #ATTRIBUTES
            if line.lower().startswith('@attribute'):

                definition = line[len('@attribute'):].strip()

                match = re.match(
                    r"""(?:"([^"]+)"|'([^']+)'|(\S+))\s+(.+)""",
                    definition
                )

                if not match:
                    raise ValueError(
                        "Invalid attribute definition: " + line
                    )

                name = match.group(1) or match.group(2) or match.group(3)

                attribute_definition = match.group(4).strip()

                attributes.append(name)

                # IDENTIFICAREA TIPULUI ATRIBUTULUI
                first_word = attribute_definition.split()[0].lower()

                if first_word in ('numeric', 'real', 'integer'):
                    attribute_types.append('numeric')

                elif attribute_definition.startswith('{'):
                    attribute_types.append('nominal')

                else:
                    attribute_types.append('other')

            #DATA
            elif line.lower().startswith('@data'):
                reading_data = True
                continue

            elif reading_data:

                row = next(
                    csv.reader([line], skipinitialspace=True)
                )

                row = [value.strip() for value in row]

                if len(row) == len(attributes):
                    data.append(row)

    return attributes, attribute_types, data


def load_arff(file_path):
    attributes, attribute_types, data = load_arff_with_types(file_path)
    return attributes, data
