"""Stream-ordered rank synchronization over peer-mapped memory."""

from ._jit import launch


def launch_inter_rank_sync(ctx: dict) -> None:
    ranks = int(ctx["R"])
    launch(
        "inter_rank_sync_impl", (ranks,),
        (ctx["meta_buf"], int(ctx["meta_chunk_padded"]), int(ctx["rank"]), int(ctx["BARRIER_OFF"])),
        header="inter_rank_sync", blocks=1, threads=min(256, (ranks + 31) // 32 * 32),
    )
