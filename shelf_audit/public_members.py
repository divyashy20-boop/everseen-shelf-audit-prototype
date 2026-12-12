"""Explicit GP reference-to-archive binding without changing canonical SKU IDs."""
from .public_planogram import reference_path


def resolve_reference_member(reference,members):
    """Allow only an exact member or the observed uppercase JPEG extension."""
    exact='Training/'+reference_path(reference)
    candidates=[p for p in (exact,exact[:-4]+'.JPG') if p in members]
    if len(candidates)>1:raise ValueError('Ambiguous archive reference; explicit adjudication required')
    if not candidates:return None
    return {'reference':reference,'member':candidates[0],
            'binding':'exact' if candidates[0]==exact else 'uppercase_JPG_extension'}
