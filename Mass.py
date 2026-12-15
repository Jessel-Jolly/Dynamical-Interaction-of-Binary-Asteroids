import numpy as np


def ellipsoid_volume(rx, ry, rz):
    """ Calculate the volume of an ellipsoid given its radii.

    Parameters:
        rx (float): Radius in x direction (km).
        ry (float): Radius in y direction (km).
        rz (float): Radius in z direction (km).

    Returns:
        float: The volume of the ellipsoid (m^3).
    """
    return (4/3) * np.pi * rx * ry * rz * 1e9

def mass_ellipsoid(rx, ry, rz, rho):
    """ Calculate the mass of an ellipsoid given its radii and density.

    Parameters:
        rx (float): Radius in x direction (km).
        ry (float): Radius in y direction (km).
        rz (float): Radius in z direction (km).
        rho (float): Density of the ellipsoid (kg/m^3).

    Returns:
        float: The mass of the ellipsoid (kg).
    """
    return rho * ellipsoid_volume(rx, ry, rz)

def hill_semimajor(m1,m2,M,ebinary,estar,astar):
    """Finds the Hills semimajor axis for binary asteroid orbit.

    Args:
        m1 (float): Mass of first asteroid.
        m2 (float): Mass of second asteroid.
        M (float): Mass of star.
        ebinary (float): Eccentrity or binary orbit.
        estar (float): Eccentricity of orbit around star.
        astar (float): Semi-major axis of orbit around star.

    Returns:
        ah (float): Hills Semi-major axis for binary orbit.
    """
    rh = astar*(1-estar)*((m1+m2)/(3*M))**(1/3)
    ah = rh/(1+ebinary)
    return ah

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    from ellipsoid import plot_ellipsoid
    from Model_Data import load_data, plot_model
    e1, e2= np.loadtxt("ellipsoids.csv", delimiter=",", skiprows=1)
    rho1 = 1930
    rho2 = 2450
    m1 = mass_ellipsoid(*e1[:3], rho1)
    m2 = mass_ellipsoid(*e2[:3], rho2)
    ah = hill_semimajor(m1,m2,1.9885e30,0.1,0.2801776,1.32405*1.496e+11)
    print(f"Mass of Body: {m1:.2e} kg")
    print(f"Mass of Head: {m2:.2e} kg")
    print(f"Total Mass: {m1+m2:.2e} kg")
    print(f"Hills Semi-Major Axis for e=0.1: {ah/1000:.2f} km")

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    vert, face = load_data("Asteroid_Model/data/vertex/ver64q.tab")
    plot_ellipsoid(*e1, ax=ax, show=False, color="b", alpha=0.8)
    plot_ellipsoid(*e2, ax=ax, show=False, color="r", alpha=0.8)
    plot_model(vert, face, step=1, elev=18, axim=-75, shade=False, ax=ax, show=False, alpha=0.45)
    
    plt.savefig("ellipsoids.pdf",dpi=300, bbox_inches="tight",pad_inches=0.2)
    plt.show()
