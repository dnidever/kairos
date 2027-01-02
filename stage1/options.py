"""Command line options of the binary model, shared by all stage 1 scripts.

Every step (joint fits, age searches, uncorrected baseline, band tests) must use the same binary
model, or their likelihoods cannot be compared.  The sbatch scripts pass the values used for the
results in the README.
"""


def add_binary_options(ap):
    """Add the options of the binary model to a command line parser.

    Parameters
    ----------
    ap : argparse.ArgumentParser
        Parser to extend.
    """
    ap.add_argument("--mf-sig", type=float, default=1e-3, help="prior width of each cluster's mass-function slope (default: Kroupa)")
    ap.add_argument("--q-sig", type=float, default=1e-3, help="prior width of each cluster's mass-ratio slope (default: flat)")
    ap.add_argument("--low-q", action="store_true", help="include companions below 0.46 of the primary's mass")


def binary_kw(a):
    """Keywords of :class:`kairos.JointFit` for the chosen binary model.

    Parameters
    ----------
    a : argparse.Namespace
        Command line options.

    Returns
    -------
    dict
        ``binaries``, ``mf_sig``, ``q_sig`` and ``low_q``.
    """
    return dict(binaries=True, mf_sig=a.mf_sig, q_sig=a.q_sig, low_q=a.low_q)
