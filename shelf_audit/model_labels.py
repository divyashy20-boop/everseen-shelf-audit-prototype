"""Label contract for pinned RF-DETR custom detection checkpoints."""


def foreground_indices(class_ids, num_classes=1):
    """Keep foreground slots; RF-DETR's trailing no-object slot is not a product.

    For the one-class model, slot 0 is product and slot 1 is background.
    Reject every other slot rather than silently turning unknown labels into products.
    """
    result = []
    for index, value in enumerate(class_ids):
        label = int(value)
        if label != value or not 0 <= label <= num_classes:
            raise ValueError(f'Unexpected RF-DETR class ID: {value}')
        if label < num_classes:
            result.append(index)
    return result
