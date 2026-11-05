
import os
from graphviz import Digraph


def visualize_tree(tree, attributes, file_name,
                   output_directory="datasets/processed"):

    if tree is None:
        raise ValueError("Decision tree is empty.")

    # Cream graficul
    dot = Digraph(name="DecisionTree")

    # Configurarea graficului
    dot.attr(
        "graph",
        rankdir="TB",
        bgcolor="white",
        pad="0.4",
        nodesep="0.5",
        ranksep="0.7"
    )

    # Stilul nodurilor
    dot.attr(
        "node",
        fontname="Arial",
        fontsize="12",
        style="filled,rounded",
        penwidth="1.5",
        margin="0.2"
    )

    # Stilul ramurilor
    dot.attr(
        "edge",
        fontname="Arial",
        fontsize="10",
        color="#64748B",
        fontcolor="#334155",
        arrowsize="0.8"
    )

    node_counter = 0

    def add_node(subtree):

        nonlocal node_counter

        current_id = f"node_{node_counter}"
        node_counter += 1

        # Daca nodul este o frunza
        if subtree["type"] == "leaf":

            dot.node(
                current_id,
                label=str(subtree["class"]),
                shape="ellipse",
                fillcolor="#DCFCE7",
                color="#16A34A",
                fontcolor="#166534"
            )

            return current_id

        # Obtinem numele atributului
        attribute_index = subtree["attribute"]
        attribute_name = attributes[attribute_index]

        # Cream nodul de decizie
        dot.node(
            current_id,
            label=attribute_name,
            shape="box",
            fillcolor="#DBEAFE",
            color="#2563EB",
            fontcolor="#1E3A8A"
        )

        # Cream ramurile
        for value, child in subtree["branches"].items():

            child_id = add_node(child)

            dot.edge(
                current_id,
                child_id,
                label=str(value)
            )

        return current_id

    # Construim arborele recursiv
    add_node(tree)

    # Cream directorul pentru rezultate
    os.makedirs(output_directory, exist_ok=True)

    # Generam imaginea PNG
    png_path = dot.render(
        filename=file_name,
        directory=output_directory,
        format="png",
        cleanup=True
    )

    # Generam imaginea SVG
    svg_path = dot.render(
        filename=file_name,
        directory=output_directory,
        format="svg",
        cleanup=True
    )

    return png_path, svg_path
