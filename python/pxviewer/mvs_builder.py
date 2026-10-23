import molviewspec as mvs

from .api import _normalized_structure_url


def create_example_view(url: str) -> str:
    """Build an example MVS scene from a structure URL."""
    url = _normalized_structure_url(url, "url")
    builder = mvs.create_builder()
    structure = builder.download(url=url).parse(format="bcif").model_structure()
    structure.component(selector="polymer").representation(type="cartoon").color(color="green")
    structure.component(selector="ligand").representation(type="ball_and_stick").color(color="#cc3399")
    return builder.get_state().model_dump_json(exclude_none=True)
