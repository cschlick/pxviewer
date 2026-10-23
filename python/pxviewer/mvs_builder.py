import molviewspec as mvs

from .api import _nonempty_text


def create_example_view(url: str) -> str:
    """Build an example MVS scene from a structure URL."""
    url = _nonempty_text(url, "url")
    builder = mvs.create_builder()
    structure = builder.download(url=url).parse(format="bcif").model_structure()
    structure.component(selector="polymer").representation(type="cartoon").color(color="green")
    structure.component(selector="ligand").representation(type="ball_and_stick").color(color="#cc3399")
    return builder.get_state().model_dump_json(exclude_none=True)
