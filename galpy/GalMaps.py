# Imports:
from astropy.io import fits
import healpy as hp
import numpy as np
from mhealpy import HealpixMap
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import sys
import pandas as pd
from astropy.wcs import WCS
import astropy.wcs.utils as utils
from astropy.coordinates import SkyCoord
import math
import aplpy
import matplotlib.ticker
from scipy.interpolate import RegularGridInterpolator

class GalMapsHeal:

    def read_healpix_file(self,input_file,verbose=False,sync=False):
        
        """
        Read GALPROP map given in healpix format.
        
        Parameters
        ----------
        input_file : str 
            Input GALPROP map in healpix format.
        verbose : boolean, optional 
            If True print more info about data. Default is False.
        sync : boolean, optional
            Option to plot synchrotron skymaps. Default is False. 
        Note
        ----
        Currently only compatible with GALPROP v57. 
        """

        print()
        print("**********************")
        print("GALPROP HEALPIX READER")
        print()
        
        # Read in galprop map:
        input_file = input_file
        hdu = fits.open(input_file)
        header = hdu[1].header

        # Get map info:
        self.ordering = header["ORDERING"]
        self.nside = header["NSIDE"]
        self.NPIX = hp.nside2npix(self.nside) # number of pixels
        self.resolution = hp.nside2resol(self.nside, arcmin=True) / 60.0 # spatial resolution
        self.resolution = format(self.resolution,'.3f')
        
        # Print info:
        print()
        print("Input file: " + str(input_file))
        print("Ordering: " + str(self.ordering))
        print("NSIDE: " + str(self.nside))
        print("Approximate resolution [deg]: " + str(self.resolution))
        print("Number of pixels: " + str(self.NPIX))
        print()

        # Get data:
        # Note: energy and data are stored as numpy records:
        self.energy = hdu[2].data # MeV
        if sync == True:
            self.energy = self.energy['Frequency'] # Hz
        else:
            self.energy = self.energy['energy'] 
        self.num_ebins = self.energy.size
        self.data = hdu[1].data
    
        # Print info verbose:
        if verbose == True:
            print()
            print("Data record:")
            print("Size: " + str(self.data.size))
            if sync == True:
                print("units: erg/cm^2/s/sr/Hz")
                print(self.data)
                print()
                print("Number of Frequency bins: " + str(self.num_ebins))
                print("Frequency array [Hz]:")
                print(self.energy)
                print() 
            else:
                print("units: ph/cm^2/s/MeV/sr")
                print(self.data)
                print()
                print("Number of Energy bins: " + str(self.num_ebins))
                print("Energy array [MeV]:")
                print(self.energy)
                print()

        return

    def make_healmap(self,energy_bin):

        """
        Define healpix object for given energy bin.
        
        Parameters
        -----------
        energy_bin : int 
            Energy slice to use for healpix object.

        Note
        ----
        This also works for synchrotron maps. Just be aware that in
        this case, the energy actually corresponds to frequency (MHz).
        """

        # Get data slice for given energy bin:
        this_ebin = "Bin" + str(energy_bin)
        ebin_data = self.data[this_ebin]
        data_indices=np.arange(len(ebin_data))

        # Define Healpix object:
        self.galmap = HealpixMap(ebin_data, nside = self.nside, scheme = self.ordering)
        self.map_energy = self.energy[energy_bin].item()

        return

    def plot_healmap(self, prefix_name, plot_type="gamma",
            plot_kwargs={}, fig_kwargs={}):

        """
        Plot healpix map.

        Parameters
        -----------
        prefix_name : str 
            Name for image.
        plot_type : str, optional
            Type of data being plotted. Options are gamma (default)
            or sync. 
        plot_kwargs : dict, optional 
            Pass any kwargs to plt.imshow().
        fig_kwargs : dict, optional 
            Pass any kwargs to plt.gca().set().
        """
        
        # Make plot:
        plot,ax = self.galmap.plot(cmap="inferno",cbar=True,**plot_kwargs)#,norm=colors.LogNorm(),cbar=True)
        ax.get_figure().set_figwidth(7)
        ax.get_figure().set_figheight(6)
        if plot_type == "gamma":
            plot.colorbar.set_label("$\mathrm{ph \ cm^{-2} \ s^{-1} \ sr^{-1} \ MeV^{-1}}$")
            formatted = f"{self.map_energy:.2f}"
            map_title = f"{prefix_name} ({formatted} MeV)"
        if plot_type == "sync":
            plot.colorbar.set_label("$\mathrm{erg \ cm^{-2} \ s^{-1} \ sr^{-1} \ Hz^{-1}}$")
            freq = self.map_energy/1e6 # MHz
            formatted = f"{freq:.2f}"
            map_title = f"{prefix_name} ({formatted} MHz)"
        plt.title(map_title, fontsize=14)
        ax.set(**fig_kwargs)
        plt.savefig(f"{prefix_name}_skymap.png",bbox_inches='tight')
        plt.show()
        plt.close()

        return

    def get_disk_region(self,theta,phi,rad):
    
        """
        Get pixels corresonding to disk region.
        
        Parameters
        ----------
        theta : float 
            Colatitude (zenith angle) in degrees, ranging from 0 - 180 degrees.
        phi : float
            Longitude (azimuthal angle) in degrees, ranging from 0 - 360 degrees..
        rad : float 
            Radius of region in degrees.
        """
       
        # Convert degree to radian:
        theta = np.radians(theta)
        phi = np.radians(phi)
        rad = np.radians(rad)
        
        # Get pixels:
        center_pix = self.galmap.ang2pix(theta,phi,lonlat=False)
        center_vec = self.galmap.pix2vec(center_pix)
        pixs = self.galmap.query_disc(center_vec,rad) 

        return pixs

    def get_polygon_region(self,theta,phi):

        """
        Get pixels corresponding to polygon region. 
        
        Parameters
        ----------
        theta : list
            List of theta values for vertices, in degrees. 
            Note that theta is the colatitude (zenith angle), 
            ranging from 0 - 180 degrees.
        phi : list   
            List of phi values for vertices, in degrees. 
            Note that phi is the longitude, ranging from 0 - 360 degrees.

        Note
        ----
        The order of the vertices matters. The polygon can't be self-intersecting,
        otherwise an "unknown exception" will be thrown.
        """
        
        # Convert lists in degrees to radians:
        # Note: healpy requires radians as input. 
        theta = np.array(theta)
        theta = np.radians(theta)
        phi = np.array(phi)
        phi = np.radians(phi) 
       
        # Make vertex array:
        vertices = []
        for i in range(0,len(theta)):
            center_pix = self.galmap.ang2pix(theta[i],phi[i],lonlat=False)
            center_vec = self.galmap.pix2vec(center_pix)
            vertices.append(list(center_vec))
        vertices = np.array(vertices)
        
        print()
        print("vertex array:")
        print("shape: " + str(vertices.shape))
        print(vertices)
        print()
        
        # Get pixels:
        pixs = self.galmap.query_polygon(vertices,inclusive=True)

        return pixs 
    
    def mask_region(self,pixs):
        
        """
        Mask region given by pixs arguement.
        
        Parameters
        ----------
        pixs : list or array
            healpy pixs to be masked.
        """

        self.galmap[pixs] = 0

        return

    def make_spectrum(self,pixs=None,sync=False):

        """
        Make average spectrum over specified region.
        
        Parameters
        ----------
        pixs : array, optional 
            Healpix pixels to use. Default is None, which uses all-sky.
        sync : boolean, optional
            Option to make synchrotron spectrum. Default is False. 
        """
        
        # Make spectrum:
        spectra_list = []
        for E in range(0,len(self.energy)):
            this_bin = "Bin%s" %str(E)
            
            # If averaging over all-sky:
            if pixs is None:
                spectra_list.append(np.mean(self.data[this_bin]))
            
            # If averaging over limited region:
            else:
                spectra_list.append(np.mean(self.data[this_bin][pixs]))
       
        if sync == True:
            self.energy = self.energy/1e6 # MHz
            self.spectra_list = spectra_list
        else:
            # Scale by energy:
            self.spectra_list = (self.energy**2)*spectra_list
        
        return

    def write_spectrum(self, savefile, data_type="gamma"):

        """
        Write spectrum to file.
        
        Parameters
        ----------
        savefile : str 
            Name of output data file (tab delimited).
        data_type : str, optional
            Data type being saved. Options are gamma (default), 
            sync, and emiss.
        """
        
        # Need to reformat energy data to be commpatible with pandas:
        self.energy = np.array(self.energy).astype("float")

        # Write to file:
        if data_type == "sync":
            d = {"frequency[MHz]":self.energy,"flux[erg/cm^2/s/sr/Hz]":self.spectra_list}
            df = pd.DataFrame(data=d)
            df.to_csv(savefile,float_format='%10.5e',index=False,\
                    sep="\t",columns=["frequency[MHz]", "flux[erg/cm^2/s/sr/Hz]"])
        if data_type == "gamma":
            d = {"energy[MeV]":self.energy,"flux[MeV/cm^2/s/sr]":self.spectra_list}
            df = pd.DataFrame(data=d)
            df.to_csv(savefile,float_format='%10.5e',index=False,\
                    sep="\t",columns=["energy[MeV]", "flux[MeV/cm^2/s/sr]"])
        if data_type == "emiss":
            d = {"energy[MeV]":self.energy,"emissivity[MeV/s/sr]":self.emissivity}
            df = pd.DataFrame(data=d)
            df.to_csv(savefile,float_format='%10.5e', index=False,\
                    sep="\t",columns=["energy[MeV]", "emissivity[MeV/s/sr]"])
        
        return

    def plot_spectrum(self, savefile, fig_kwargs={}):

        """
        Plot map spectrum.
        
        Parameters
        ----------
        savefile : str 
            Name of saved image file.
        fig_kwargs : dict, optional
            Pass any kwargs to plt.gca().set()
        """

        # Setup figure:
        fig = plt.figure(figsize=(9,6))
        ax = plt.gca()
            
        # Plot:
        plt.loglog(self.energy,self.spectra_list)
        
        plt.ylim(1e-5,1e-1)
        plt.xlabel("Energy [MeV]", fontsize=14)
        plt.ylabel("$\mathrm{E^2 \ dN/dE \ [\ MeV \ cm^{-2} \ s^{-1} \ sr^{-1}]}$",fontsize=14)
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        ax.tick_params(axis='both',which='major',length=9)
        ax.tick_params(axis='both',which='minor',length=5)
        ax.set(**fig_kwargs)
        plt.grid(ls=":",color="grey",alpha=0.3,lw=1)
        plt.savefig(savefile,bbox_inches='tight')
        plt.show()
        plt.close()

        return

    def get_emissivity_3d(self, emiss_file, save_prefix, x=None, y=None, z=None,
            make_plot=True, fig_kwargs={}, write=True, average_radius=None,
            average_height=None):

        """
        Get emissivity in units of MeV/s/sr per H atom.

        By default this is the emissivity of the single grid cell nearest to
        (x, y, z). With average_radius, it is the mean over all cells within
        that distance of (x, y) in the plane and within average_height of z,
        e.g. the local ISM for comparison with measured local emissivities.

        Parameters
        ----------
        emiss_file : str
            GALPROP emissivity file. The array in this file has shape
            (E, z, y, x).
        save_prefix : str
            Prefix for saved outputs.
        x : float, optional
            x distance in kpc. Default is None, in which case x will
            be at the location of the Sun: RSUN from the file header,
            or 8.5 kpc if RSUN is absent.
        y : float, optional
            y distance in kpc. Default is None, in which case y will
            be 0 corresponding to the direction of the Sun.
        z : float, optional
            z distance in kpc. Default is None, for which the midpoint
            is used, corresponding to the Galactic plane.
        make_plot : bool, optional
            Option to plot emissivity.
        fig_kwargs : dict, optional
            Pass any kwargs to plt.gca().set()
        write : bool, optional
            Option to write emissivity to dat file. Defaul is True.
        average_radius : float, optional
            Radius in kpc, in the Galactic plane, of the region to average
            over around (x, y), e.g. 1.0 for the local ISM. Default is None:
            no averaging, only the nearest cell. If no cell centre is within
            the radius, the nearest cell is used.
        average_height : float, optional
            Half-thickness in kpc of the region in z, around z. Default is
            None: only the z plane nearest to z. Used only with
            average_radius.
        """

        emiss_hdu = fits.open(emiss_file)
        emiss_array = emiss_hdu[0].data

        print()
        print("data shape (E, z, y, x): " + str(emiss_array.shape))
        print()

        # Grid coordinates (kpc).
        # x points from the Galactic center to the Sun, y is perpendicular to
        # x in the direction of Galactic rotation, z points toward the North
        # Galactic pole.
        x_array = np.asarray(emiss_hdu[1].data["GAL-X"], dtype=float)
        y_array = np.asarray(emiss_hdu[2].data["GAL-Y"], dtype=float)
        z_array = np.asarray(emiss_hdu[3].data["GAL-Z"], dtype=float)

        if x is None:
            x = float(emiss_hdu[0].header.get("RSUN", 8.5))  # location of Sun
        if y is None:
            y = 0
        if z is None:
            z = 0

        idx = np.abs(x_array - x).argmin().item()
        idy = np.abs(y_array - y).argmin().item()
        idz = np.abs(z_array - z).argmin().item()

        if average_radius is None:
            print()
            print("x distance from GC: " + str(x_array[idx].item()) + " kpc")
            print("y distance from GC: " + str(y_array[idy].item()) + " kpc")
            print("z distance from GC: " + str(z_array[idz].item()) + " kpc")
            print()

            # Get emissivity array:
            self.emissivity = np.array(emiss_array[:,idz,idy,idx].tolist())

        else:
            # Cells within average_radius of (x, y) in the plane, and within
            # average_height of z (only the nearest z plane if None). tol
            # keeps cells exactly on the boundary despite rounding in the
            # stored grid coordinates.
            tol = 1e-6  # kpc
            in_x = np.flatnonzero(np.abs(x_array - x) <= average_radius + tol)
            in_y = np.flatnonzero(np.abs(y_array - y) <= average_radius + tol)
            if average_height is None:
                in_z = np.array([idz])
            else:
                in_z = np.flatnonzero(np.abs(z_array - z) <= average_height + tol)
                if in_z.size == 0:
                    in_z = np.array([idz])

            xx, yy = np.meshgrid(x_array[in_x], y_array[in_y])  # (y, x)
            in_circle = np.hypot(xx - x, yy - y) <= average_radius + tol
            if not in_circle.any():
                in_x, in_y = np.array([idx]), np.array([idy])
                in_circle = np.ones((1, 1), dtype=bool)

            # (E, z, y, x) block around the region, then the cells inside it.
            block = np.asarray(
                emiss_array[:, in_z[0]:in_z[-1] + 1,
                            in_y[0]:in_y[-1] + 1,
                            in_x[0]:in_x[-1] + 1], dtype=float)
            block = block[:, in_z - in_z[0]][:, :, in_y - in_y[0]][:, :, :, in_x - in_x[0]]
            cells = block[:, :, in_circle]  # (E, z, n_cells_in_plane)
            cells = cells.reshape(cells.shape[0], -1)

            n_cells = cells.shape[1]
            print()
            print(f"Averaging over {n_cells} cells within {average_radius} kpc "
                  f"of (x, y) = ({x}, {y}) kpc in the plane and z = "
                  f"{z_array[in_z].min():.3f} to {z_array[in_z].max():.3f} kpc")
            print()

            # Get emissivity array (mean per H atom over the cells):
            self.emissivity = cells.mean(axis=1)
            self.emissivity_cell_spread = cells.std(axis=1)

        # Get energy array:
        self.energy = emiss_hdu[4].data["Energy"]

        emiss_hdu.close()

        # Plot:
        if make_plot == True:
            self.plot_emissivity(self.emissivity, self.energy, save_prefix, fig_kwargs=fig_kwargs)

        # Save to dat file:
        if write == True:
            self.write_spectrum(f"{save_prefix}_emiss.dat", data_type="emiss")

        return

    def plot_emissivity(self, emiss_array, emiss_energy, save_prefix, fig_kwargs={}):

        """
        Plot emissivity in units of MeV/s/sr.
        
        Parameters
        ----------
        emiss_array : array
            Array object from GALPROP emissivity file. This has shape
            (1, E, z, r), with z = scale height and r = radial distance.  
        emiss_energy : array
            Energy array. 
        save_prefix : str 
            Prefix of saved image file.
        fig_kwargs : dict, optional
            Pass any kwargs to plt.gca().set() 
        """
    
        # Setup figure:
        fig = plt.figure(figsize=(9,6))
        ax = plt.gca()
            
        # Plot:
        plt.loglog(emiss_energy, emiss_array)
        
        plt.xlabel("Energy [MeV]", fontsize=14)
        plt.ylabel("$\mathrm{E^2 \ Emissivity \ [\ MeV \ s^{-1} \ sr^{-1}]}$",fontsize=14)
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        ax.tick_params(axis='both',which='major',length=9)
        ax.tick_params(axis='both',which='minor',length=5)
        ax.set(**fig_kwargs)
        plt.grid(ls=":",color="grey",alpha=0.3,lw=1)
        plt.savefig(f"{save_prefix}_emissivity.pdf",bbox_inches='tight')
        plt.show()
        plt.close()

        return

    def CR_spectra_2d(self, nuclei_file, species, r=None, z=None,
            write=False, make_plot=False, fig_kwargs=None):

        """
        Get and optionally plot a CR spectrum from a 2D GALPROP model.

        Parameters
        ----------
        nuclei_file : str
            Output nuclei file from GALPROP.
        species : str
            Name of species. Must match a name in the NUCLEI extension.
        r : float, optional
            Galactocentric radius in kpc. Default is None, which uses
            RSUN from the file header, or 8.5 kpc if RSUN is absent.
        z : float, optional
            Height above the Galactic plane in kpc. Default is None,
            which uses z = 0.
        write : boolean, optional
            Option to save spectrum to dat file. Default is False.
        make_plot : boolean, optional
            Option to plot spectrum. Default is True.
        fig_kwargs : dict, optional
            Pass any kwargs to plt.gca().set().

        Returns
        -------
        energy : array
            Kinetic energy in MeV/nucleon for nuclei, or MeV for leptons.
        spec : array
            Energy-squared-weighted CR spectrum, as stored in the file.
            Units are (MeV/nucleon) cm^-2 s^-1 sr^-1 for nuclei,
            or MeV cm^-2 s^-1 sr^-1 for leptons.

        Notes
        -----
        Uses the nearest stored r and z coordinates; no interpolation.
        Coordinates outside the stored range raise a ValueError.
        The selected coordinates are printed.
        """

        if fig_kwargs is None:
            fig_kwargs = {}

        print()
        print("Species: " + species)
        print()

        # Read file:
        with fits.open(nuclei_file) as hdu:

            # Energy and spatial arrays:
            energy = np.array(hdu["Energy"].data["Energy"], dtype=float)
            r_array = np.array(hdu["GAL-R"].data["GAL-R"], dtype=float)
            z_array = np.array(hdu["GAL-Z"].data["GAL-Z"], dtype=float)

            # Default location of Sun:
            if r is None:
                r = hdu[0].header.get("RSUN", 8.5)
            if z is None:
                z = 0.0

            # Check requested coordinates:
            for name, value, grid in [
                    ("r", r, r_array), ("z", z, z_array)]:
                if (not np.isfinite(value)
                        or value < grid.min() or value > grid.max()):
                    raise ValueError(
                        f"{name} = {value} kpc is outside the stored "
                        f"range [{grid.min()}, {grid.max()}] kpc."
                    )

            # Get nearest spatial indices:
            idr = np.abs(r_array - r).argmin().item()
            idz = np.abs(z_array - z).argmin().item()

            print("r distance from GC: " + str(r_array[idr]) + " kpc")
            print("z distance from plane: " + str(z_array[idz]) + " kpc")
            print()

            # Get nuclear info:
            nuc = hdu["NUCLEI"].data
            nuc_list = np.char.strip(np.array(nuc["Name"], dtype=str))
            matches = np.where(nuc_list == species)[0]

            if len(matches) == 0:
                raise ValueError(
                    f"Species '{species}' not found. Available species: "
                    + ", ".join(np.unique(nuc_list))
                )

            # Use first matching entry, as in CR_spectra_3d:
            idn = matches[0].item()
            mass_number = int(nuc["A"][idn])

            data = hdu[0].data
            print("Data shape (Nuclei, energy, z, r): " + str(data.shape))
            print()

            # Extract spectrum; already weighted by energy squared:
            spec = np.array(data[idn, :, idz, idr], dtype=float)

        if write == True:

            # Keep the same output format as CR_spectra_3d:
            d = {"KE[MeV]": energy, "flux[MeV/cm^2/s/sr]": spec}
            df = pd.DataFrame(data=d)
            df.to_csv(
                f"{species}_spectrum.dat",
                float_format='%10.5e', index=False, sep="\t",
                columns=["KE[MeV]", "flux[MeV/cm^2/s/sr]"]
            )

        if make_plot == True:

            # Setup figure:
            fig = plt.figure(figsize=(9,6))
            ax = plt.gca()

            # Plot:
            plt.loglog(energy, spec)

            energy_unit = "MeV" if mass_number == 0 else "MeV/nucleon"
            plt.xlabel(f"Kinetic energy [{energy_unit}]", fontsize=14)
            plt.ylabel(
                rf"$E^2\,dN/dE$ [{energy_unit} "
                r"$\mathrm{cm^{-2}\,s^{-1}\,sr^{-1}}$]",
                fontsize=14
            )
            plt.title(
                f"{species}: r = {r_array[idr]:g} kpc, "
                f"z = {z_array[idz]:g} kpc",
                fontsize=14
            )
            plt.xticks(fontsize=14)
            plt.yticks(fontsize=14)
            ax.tick_params(axis='both', which='major', length=9)
            ax.tick_params(axis='both', which='minor', length=5)
            ax.set(**fig_kwargs)
            plt.grid(ls=":", color="grey", alpha=0.3, lw=1)
            plt.show()
            plt.close(fig)

        return energy, spec

    def CR_spectra_3d(
        self, nuclei_file, species, x=None, write=False, *,
        y=0.0, z=0.0
    ):
        """
        Return kinetic energy and E^2 J at (x, y, z) kpc.

        If x is None, use the solar x coordinate recorded in the FITS header.
        y and z default to zero. Nonzero y or z requires nuclei_full_...
        """
        with fits.open(nuclei_file, memmap=True) as hdu:
            data = hdu[0].data

            x_grid = np.asarray(hdu["GAL-X"].data["GAL-X"], dtype=float)
            z_grid = np.asarray(hdu["GAL-Z"].data["GAL-Z"], dtype=float)
            energy = np.asarray(hdu["Energy"].data["Energy"], dtype=float)

            names = np.char.strip(
                np.asarray(hdu["NUCLEI"].data["Name"]).astype(str)
            )
            matches = np.flatnonzero(names == species)
            if len(matches) != 1:
                raise ValueError(
                    f"Species {species!r} not found. "
                    f"Available species: {names.tolist()}"
                )
            ispecies = int(matches[0])

            x_target = (
                float(hdu[0].header.get("RSUN", 8.5))
                if x is None else float(x)
            )
            ix = int(np.abs(x_grid - x_target).argmin())

            if data.ndim == 5:
                # Full output: (species, energy, z, y, x)
                y_grid = np.asarray(hdu["GAL-Y"].data["GAL-Y"], dtype=float)
                iy = int(np.abs(y_grid - y).argmin())
                iz = int(np.abs(z_grid - z).argmin())

                spec = np.array(
                    data[ispecies, :, iz, iy, ix], dtype=float
                )
                y_used = y_grid[iy]

            elif data.ndim == 4:
                # Reduced output stores only the plane near y=z=0.
                if not np.isclose(y, 0.0) or not np.isclose(z, 0.0):
                    raise ValueError(
                        "Nonzero y or z requires the nuclei_full_... file."
                    )

                iz = int(np.abs(z_grid).argmin())
                spec = np.array(
                    data[ispecies, :, iz, ix], dtype=float
                )
                y_used = 0.0

            else:
                raise ValueError(
                    f"Expected 4D reduced or 5D full nuclei data; "
                    f"found shape {data.shape}"
                )

            print(
                f"{species}: x={x_grid[ix]:.4f}, "
                f"y={y_used:.4f}, z={z_grid[iz]:.4f} kpc"
            )

        if write:
            np.savetxt(
                f"{species}_spectrum.dat",
                np.column_stack((energy, spec)),
                header="KE_MeV  E2_times_differential_intensity",
            )

        return energy, spec

    def CR_azimuthal_profile_3d(
        self,
        nuclei_file,
        species,
        z=0.0,
        n_radii=100,
        n_azimuth=180,
        write=False,
        emin=None,
        emax=None,
        ):
        """Return the azimuthal mean of energy-integrated CR intensity.

        Parameters
        ----------
        nuclei_file : str
            GALPROP nuclei_full_... FITS file.
        species : str
            Species name in the NUCLEI extension.
        z : float
            Height in kpc. Uses the nearest grid plane.
        n_radii, n_azimuth : int
            Number of radial points and azimuthal samples.
        write : bool
            Save the resulting profile to a text file.
        emin, emax : float or None
            Integration limits in MeV (MeV/nucleon for nuclei).
            None uses the corresponding end of the FITS energy grid.

        Returns
        -------
        radii, profile : ndarray, ndarray
            Radius in kpc and integrated intensity in
            cm^-2 s^-1 sr^-1.
        """
        if n_radii < 2 or n_azimuth < 4:
            raise ValueError("Use at least 2 radii and 4 azimuth samples.")

        with fits.open(nuclei_file, memmap=True) as hdu:
            data = hdu[0].data
            if data.ndim != 5:
                raise ValueError(
                    "Azimuthal averages require a nuclei_full_... file."
                )

            x_grid = np.asarray(
                hdu["GAL-X"].data["GAL-X"], dtype=float
            ).copy()
            y_grid = np.asarray(
                hdu["GAL-Y"].data["GAL-Y"], dtype=float
            ).copy()
            z_grid = np.asarray(
                hdu["GAL-Z"].data["GAL-Z"], dtype=float
            ).copy()
            energy = np.asarray(
                hdu["Energy"].data["Energy"], dtype=float
            ).copy()

            if len(energy) < 2 or np.any(np.diff(energy) <= 0):
                raise ValueError(
                    "The GALPROP energy grid must increase strictly."
                )

            lo = energy[0] if emin is None else float(emin)
            hi = energy[-1] if emax is None else float(emax)

            if not (
                np.isfinite(lo)
                and np.isfinite(hi)
                and energy[0] <= lo < hi <= energy[-1]
            ):
                raise ValueError(
                    f"Require {energy[0]:g} <= emin < emax <= "
                    f"{energy[-1]:g} MeV "
                    "(MeV/nucleon for nuclei)."
                )

            names = np.char.strip(
                np.asarray(hdu["NUCLEI"].data["Name"]).astype(str)
            )
            matches = np.flatnonzero(names == species)
            if len(matches) != 1:
                raise ValueError(
                    f"Species {species!r} not found: {names.tolist()}"
                )

            iz = int(np.abs(z_grid - z).argmin())

            # FITS image axes: (species, energy, z, y, x).
            # GALPROP stores E^2 J(E), so divide by E^2 before integrating.
            e2j = data[int(matches[0]), :, iz, :, :]

            def intensity_at(e):
                """Interpolate J(E) at an integration boundary."""
                upper = int(np.searchsorted(energy, e, side="left"))
                if upper == len(energy):
                    upper -= 1

                if energy[upper] == e:
                    return (
                        np.asarray(e2j[upper], dtype=float)
                        / energy[upper] ** 2
                    )

                lower = upper - 1
                fraction = (
                    (e - energy[lower])
                    / (energy[upper] - energy[lower])
                )
                j_lower = (
                    np.asarray(e2j[lower], dtype=float)
                    / energy[lower] ** 2
                )
                j_upper = (
                    np.asarray(e2j[upper], dtype=float)
                    / energy[upper] ** 2
                )
                return j_lower + fraction * (j_upper - j_lower)

            previous_energy = lo
            previous_j = intensity_at(lo)
            intensity_plane = np.zeros_like(previous_j)

            # Trapezoidal integration, including interpolated endpoints.
            for index in np.flatnonzero(
                (energy > lo) & (energy < hi)
            ):
                current_energy = energy[index]
                current_j = (
                    np.asarray(e2j[index], dtype=float)
                    / current_energy ** 2
                )
                intensity_plane += (
                    (current_energy - previous_energy)
                    * (previous_j + current_j)
                    / 2
                )
                previous_energy = current_energy
                previous_j = current_j

            final_j = intensity_at(hi)
            intensity_plane += (
                (hi - previous_energy)
                * (previous_j + final_j)
                / 2
            )

        interpolator = RegularGridInterpolator(
            (y_grid, x_grid),
            intensity_plane,
            bounds_error=True,
        )

        # Keep every sampled circle inside the rectangular spatial grid.
        r_max = min(
            x_grid[-1],
            -x_grid[0],
            y_grid[-1],
            -y_grid[0],
        )
        radii = np.linspace(0.0, r_max, n_radii)
        theta = np.linspace(
            0.0, 2 * np.pi, n_azimuth, endpoint=False
        )

        x = radii[:, None] * np.cos(theta)[None, :]
        y = radii[:, None] * np.sin(theta)[None, :]

        points = np.column_stack(
            (
                np.clip(y.ravel(), y_grid[0], y_grid[-1]),
                np.clip(x.ravel(), x_grid[0], x_grid[-1]),
            )
        )
        profile = (
            interpolator(points)
            .reshape(n_radii, n_azimuth)
            .mean(axis=1)
        )

        print(
            f"{species}: z={z_grid[iz]:.4f} kpc; "
            f"integrated over {lo:g}–{hi:g} MeV "
            "(per nucleon for nuclei)"
        )

        if write:
            np.savetxt(
                f"{species}_azimuthal_profile_"
                f"{lo:g}-{hi:g}MeV.dat",
                np.column_stack((radii, profile)),
                header=(
                    f"emin={lo:g} emax={hi:g} MeV "
                    "(per nucleon for nuclei)\n"
                    "radius_kpc  integral_J_dE_cm-2_s-1_sr-1"
                ),
            )

        return radii, profile

    def gal2mega(self, file_type, output_file, use_2d=False):

        """
        Convert GALPROP map to MEGAlib cosima input.
        
        Parameters
        ----------
        file_type : str
            'fits' for mapcupe fits file or 'heal' for healpix file.
        output_file : str
            Name of output file (do not include .dat). 
        use_2d : boolean, optional
            option to use 2d FITS file. Default is False (corresponding to 3d).
        
        Note
        ----
        The code supports non-all-sky input images. The MEGAlib input will still be all-sky,
        but the flux will be set to 0 for pixels outside of the input image. This is
        currently only supported in 2d mode. 
        """
        
        # Make energy array:
        energy_list = []
        for each in self.energy[:21]: 
            this_energy = float('{:.1f}'.format(each*1000.0)) # convert to keV and format
            energy_list.append(this_energy)
        print() 
        print("energy list [keV]:")
        print(energy_list)
        print()

        # Define phi (PA), theta (TA), and energy (EA) points:
        PA = np.arange(-179.5,181.5,1)
        TA = np.arange(0,180.5,0.5)
        EA = np.array(energy_list)

        # Convert PA to file input:
        PA_line = "PA"
        for i in range(0,len(PA)):
            PA_line += " " + str(PA[i])

        # Convert TA to file input:
        TA_line = "TA"
        for i in range(0,len(TA)):
            TA_line += " " + str(TA[i])

        # Convert EA to file input:
        EA_line = "EA"
        for i in range(0,len(EA)):
            EA_line += " " + str(EA[i])

        # Write file:
        f = open(output_file + ".dat","w")
        f.write("IP LIN\n")
        f.write(PA_line + "\n")
        f.write(TA_line + "\n")
        f.write(EA_line + "\n")
            
        image_pix=0
        # Make main:
        for E in range(0,len(energy_list)):
    
            this_E_list = []
            for i in range(0,len(PA)):
                
                if PA[i] > 0:
                    this_l = PA[i]
                if PA[i] < 0:
                    this_l = 360 + PA[i]

                for j in range(0,len(TA)):
        
                    this_b = 90-TA[j]
                    
                    # to get flux from healpix map:
                    if file_type == "heal":
                        
                        theta = np.radians(TA[j])
                        phi = np.radians(this_l)
                        this_ebin = "Bin%s" %str(E)
                        this_pix = self.galmap.ang2pix(theta,phi,lonlat=False)
                        this_flux = self.data[this_ebin][this_pix] / 1000.0 # ph/cm^2/s/keV/sr

                    # to get flux from mapcube:
                    if file_type == "fits":
                       
                        if use_2d == True:
                            pixs = self.wcs.all_world2pix(np.array([[this_l,this_b]]),0)
                         
                            # Check that pixel is in image:
                            if (0 <= pixs[0][0] < self.wcs.pixel_shape[0]) and (0 <= pixs[0][1] < self.wcs.pixel_shape[1]):
                                this_l_pix = int(math.floor(pixs[0][0]))
                                this_b_pix = int(math.floor(pixs[0][1]))
                                this_flux = self.data[this_b_pix,this_l_pix] / 1000.0 # ph/cm^2/s/keV/sr
                                image_pix += 1
                            # If not, set flux to zero:
                            else:
                                print("WARNING: Pixel out of input map! Setting flux to zero.")
                                this_flux = 0.0
                        else:
                            pixs = self.wcs.all_world2pix(np.array([[this_l,this_b,0]]),0)
                            
                            # Check that pixel is in image:
                            if (0 <= pixs[0][0] < self.wcs.pixel_shape[0]) and (0 <= pixs[0][1] < self.wcs.pixel_shape[1]):
                                this_l_pix = int(math.floor(pixs[0][0]))
                                this_b_pix = int(math.floor(pixs[0][1]))
                                this_flux = self.data[E,this_b_pix,this_l_pix] / 1000.0 # ph/cm^2/s/keV/sr
                                image_pix += 1
                            # If not, set flux to zero:
                            else:
                                print("WARNING: Pixel out of input map! Setting flux to zero.")
                                this_flux = 0.0

                    # Format:
                    this_flux = float('{:.5e}'.format(this_flux))

                    # Write line:
                    this_line = "AP " + str(i) + " " + str(j) + " " + str(E) + " " + str(this_flux) + "\n"
                    f.write(this_line)
                   
        # Close file:
        f.write("EN")
        f.close()
       
        if file_type == "fits":
            print("total image pixels used (for all E bins): " + str(image_pix))
        
        return
    
class GalMapsFITS(GalMapsHeal):

    def read_fits_file(self, input_file, sync=False):

        """Read GALPROP map given in fits format.

        Parameters
        ----------
        input_file : str
            Name of input GALPROP  FITS file.
        sync : bool, optional
            Option to read syncrtron skymap (default is False).
        """
        print()
        print("**********************")
        print("GALPROP Fits READER")
        print()

        hdu = fits.open(input_file)
        self.data = hdu[0].data
        self.energy = hdu[1].data
        if sync == True:
            self.energy = self.energy['Frequency']
        else:
            self.energy = self.energy['Energy']
        header = hdu[0].header
        self.wcs = WCS(header)

        return

    def read_fits_objects(self, energy, data, wcs):

        """Read input objects defining FITS file.

        Parameters
        ----------
        energy : list
            List of energies in MeV.
        data : array
            FITS data array in ph/cm2/s/MeV/sr. 
            Can be 2d or 3d. 
        wcs : WCS object
            Specifies world coordinate system from FITS file. 
            Use WCS(header)
        """
        
        self.data = data
        self.energy = energy
        self.wcs = wcs

        return

    def get_fits_region(self, lat, lon, lon2=[], use_2d=False):

        """
        Get pixels for specified spatial region.
        
        Parameters
        ----------
        lat : list 
            Min and max Galactic latitude of region, inclusive. 
        lon : list 
            Min and max Galactic longitude of region, inclusive.
        lon2 : list, optional
            Min and max Galactic longtitude of region (inclusive, exclusive). 
            This arguement compliments 'lon' for regions about the 
            Galactic center, since l ranges from 0 - 360 degrees. 
        """

        # Make ra and dec lists:
        if use_2d == True:
            index_array = np.argwhere(self.data[:,:] < 1e50) #arbitrary condition to ensure all pixels are extracted
        else:
            index_array = np.argwhere(self.data[0,:,:] < 1e50) #arbitrary condition to ensure all pixels are extracted
        ralist = []
        declist = []
        for each in index_array:
            ra = each[1]
            dec = each[0]
            ralist.append(ra)
            declist.append(dec)

        # Transfer pixels in wcs to sky coordinates:
        coords = utils.pixel_to_skycoord(ralist,declist,self.wcs)
    
        # Define keep index:
        
        # longitude main:
        i1 = (coords.l.deg>=lon[0]) & (coords.l.deg<=lon[1])
        
        # A second condition is needed for regions centered on the Galactic center, 
        # since l ranges from 0 - 360 degrees.
        if len(lon2) != 0:
            i2 = (coords.l.deg>=lon2[0]) & (coords.l.deg<lon2[1])
            l_cond = i1 | i2
        if len(lon2) == 0:
            l_cond = i1 
        
        # latitude condition:
        b_cond = (coords.b.deg>=lat[0]) & (coords.b.deg<=lat[1])
        
        # define keep index:
        keep_index = b_cond & l_cond

        # Convert sky coordinates in wcs back to pixels:
        pixs_SR =  utils.skycoord_to_pixel(coords[keep_index],self.wcs,mode="wcs")

        # Need to convert float to int
        # Note: need to round fist, since int rounds towards zero
        SR0 = np.round(pixs_SR[0]).astype(int)
        SR1 = np.round(pixs_SR[1]).astype(int)
     
        return [SR0,SR1]
 
    def make_spectrum(self, pixs=None, use_2d=False, sync=False, mode="mean"):

        """
        Make spectrum by averaging over specified region.
        
        Parameters
        ----------
        pixs : list, optional
            Pixels of region to be used for calculation.
            Should be a list containing SRO and SR1, 
            returned from self.gets_fits_region.
        use_2d : boolean, optional
            Option to use 2d FITS file. Default is False, 
            corresponding to 3d. 
        sync : boolean, optional
            Option to calculate synchrotron spectrum. Default is False.
            Note: Synchrotron skymaps have units of specific intensity,
            i.e., [erg/cm2/s/sr/Hz]. 
        mode : str, optional
            Either mean or sum. Default is mean. 
        """
 
        spectra_list = []
        for E in range(0,len(self.energy)):
         
            if use_2d == False:
                # Get average over all-sky:
                if pixs is None:
                    if mode == "mean":
                        spectra_list.append(np.mean(self.data[E,:,:]))
                    if mode == "sum":
                        spectra_list.append(np.sum(self.data[E,:,:]))
    
                # Get average over specified region:
                else:
                    if mode == "mean":
                        spectra_list.append(np.mean(self.data[E,pixs[1],pixs[0]]))
                    if mode == "sum":
                        spectra_list.append(np.sum(self.data[E,pixs[1],pixs[0]]))

            if use_2d == True:
                # Get average over all-sky:
                if pixs is None:
                    if mode == "mean":
                        spectra_list.append(np.mean(self.data[:,:]))
                    if mode == "sum":
                        spectra_list.append(np.sum(self.data[:,:]))

                # Get average over specified region:
                else:
                    if mode == "mean":
                        spectra_list.append(np.mean(self.data[pixs[1],pixs[0]]))
                    if mode == "sum":
                        spectra_list.append(np.sum(self.data[pixs[1],pixs[0]]))
    
        spectra_list = np.array(spectra_list)
        
        if sync == True:
            self.energy = self.energy/1e6 # MHz
            self.spectra_list = spectra_list
        
        else:
            self.spectra_list = (self.energy**2)*spectra_list

        return

    def get_emissivity(self, emiss_file, save_prefix, r=None, z=None,
            make_plot=True, fig_kwargs={}, write=True, average_radius=None,
            average_height=None):

        """
        Get emissivity in units of MeV/s/sr per H atom.

        By default this is the emissivity at the single (r, z) grid point
        nearest to the Sun. With average_radius, it is the mean over a disk of
        that radius around the Sun in the Galactic plane (and over
        +/- average_height in z), e.g. the local ISM for comparison with
        measured local emissivities. The model is axisymmetric, so each
        radial bin is weighted by the area of the disk it covers; this is the
        same as averaging a 3D grid over the disk (get_emissivity_3d).

        Parameters
        ----------
        emiss_file : str
            GALPROP emissivity file. The array in this file has shape
            (1, E, z, r), with z = scale height and r = radial distance.
        save_prefix : str
            Prefix for saved outputs.
        r : float, optional
            Radial distance in kpc. Default is None: RSUN from the file
            header, or 8.5 kpc if RSUN is absent.
        z : int, optional
            Scale height bin index. Corresponds to z binning in
            galadef file. Default is None, for which the midpoint is
            used, corresponding to the Galactic plane.
        make_plot : bool, optional
            Option to plot emissivity.
        fig_kwargs : dict, optional
            Pass any kwargs to plt.gca().set()
        write : bool, optional
            Option to write emissivity to dat file. Defaul is True.
        average_radius : float, optional
            Radius in kpc of the disk around the Sun (in the plane) to
            average over, e.g. 1.0 for the local ISM. Default is None: no
            averaging, only the nearest grid point.
        average_height : float, optional
            Half-thickness in kpc of the region in z, around the z plane
            used. Default is None: only that z plane. Needs a GAL-Z extension
            in the file. Used only with average_radius.
        """

        emiss_hdu = fits.open(emiss_file)
        emiss_array = emiss_hdu[0].data

        print()
        print("data shape (E, z, r): " + str(emiss_array.shape))
        print()

        if r is None:
            r = float(emiss_hdu[0].header.get("RSUN", 8.5))  # location of Sun

        # Extract the radius column from your FITS_rec array.
        r_values = emiss_hdu["GAL-R"].data
        r_values = np.asarray(r_values["GAL-R"], dtype=float)

        # Find the index of the closest value.
        r_index = int(np.argmin(np.abs(r_values - r)))

        if z is None:
            # Galactic plane:
            z = math.floor(emiss_array.shape[1]/2.0)

        if average_radius is None:
            if r_values[r_index] != r:
                print(f"Warning: r={r} not found; using closest value r={r_values[r_index]}.")

            # Get emissivity at the grid point:
            self.emissivity = np.array(emiss_array[:,z,r_index].tolist())

        else:
            # z planes: the chosen one, or all within average_height of it.
            tol = 1e-6  # kpc; keeps grid points exactly on the boundary
            if average_height is None:
                z_indices = np.array([z])
            else:
                try:
                    z_values = np.asarray(emiss_hdu["GAL-Z"].data["GAL-Z"], dtype=float)
                except KeyError:
                    raise ValueError(f"average_height needs a GAL-Z extension in {emiss_file}")
                z_indices = np.flatnonzero(np.abs(z_values - z_values[z]) <= average_height + tol)

            # Weight of each radial bin: the area of the disk (radius
            # average_radius, centred at the Sun) that falls in that bin.
            # Sampled on a fine grid of radii; each sample is given to the
            # nearest radial grid point.
            r_fine = np.linspace(max(r - average_radius, 0.0), r + average_radius, 4001)
            r_fine = r_fine[r_fine > 0]
            with np.errstate(invalid="ignore", divide="ignore"):
                cos_half_angle = (r_fine**2 + r**2 - average_radius**2) / (2 * r_fine * r)
            arc = 2 * np.arccos(np.clip(cos_half_angle, -1.0, 1.0))  # angle inside the disk
            nearest = np.abs(r_fine[:, None] - r_values[None, :]).argmin(axis=1)
            weights = np.bincount(nearest, weights=r_fine * arc, minlength=len(r_values))
            if weights.sum() == 0:
                weights[r_index] = 1.0
            weights = weights / weights.sum()

            # Mean over the z planes, then the area-weighted mean over radius.
            cells = np.asarray(emiss_array[:, z_indices, :], dtype=float).mean(axis=1)  # (E, r)
            self.emissivity = cells @ weights
            self.emissivity_cell_spread = np.sqrt(((cells - self.emissivity[:, None])**2) @ weights)

            used = np.flatnonzero(weights > 0)
            print()
            print(f"Averaging over a disk of {average_radius} kpc around r = {r} kpc: "
                  f"{used.size} radial bins (r = {r_values[used].min():.3f} to "
                  f"{r_values[used].max():.3f} kpc), {z_indices.size} z plane(s)")
            print()

        emiss_hdu.close()

        # Get energy array:
        energy_file = emiss_file.replace("emiss","mapcube")
        self.read_fits_file(energy_file)

        # Plot:
        if make_plot == True:
            self.plot_emissivity(self.emissivity, self.energy, save_prefix, fig_kwargs=fig_kwargs)

        # Save to dat file:
        if write == True:
            self.write_spectrum(f"{save_prefix}_emiss.dat", data_type="emiss")

        return

    def plot_galprop_skymap(self, fits_file, prefix_name, 
            energy_index=0, vmin=None, vmax=None, plot_type="gamma"):
        
        """
        Plot a GALPROP skymap.
        
        Parameters
        ----------
        fits_file : str
            Input GALRPOP mapcube.
        prefix_name : str
            Prefix of saved image.
        energy_index : int, optional
            Energy index to plot (default is 0).
        vmin : float, optional
            Min value for plotting (default is None).
        vmax : float, optional
            Max value for plotting (default is None).
        plot_type : str, optional
            Type of data being plotted. Options are 
            gamma (default) or sync. 
        """

        # Load FITS file:
        with fits.open(fits_file) as hdul:
            data = hdul[0].data    # (E, lat, lon)
            header = hdul[0].header
            energy = hdul[1].data
            ne, ny, nx = data.shape

        # Extract correct 2D MAP for this energy bin:
        m = data[energy_index, :, :]
        
        # Rotate data to proper Galactic coords:
        m = np.roll(m, -m.shape[1] // 2, axis=1)
        m = np.fliplr(m)

        # Update header accordingly:
        header['CRPIX1'] = nx/2 + 0.5
        header['CRVAL1'] = 0.0
        header['CDELT1'] = -header['CDELT1']

        # Mask values <= 0 for log plot:
        m = np.where(m > 0, m, np.nan)

        # Extract ONLY the celestial part of the WCS:
        w = WCS(header).celestial

        # Mollweide projection from WCS:
        fig = plt.figure(figsize=(10, 5))
        ax = fig.add_subplot(111, projection=w)

        # Log scaling
        norm = colors.LogNorm(vmin=vmin, vmax=vmax)

        # Plot image with WCS transform
        im = ax.imshow(m, origin='lower', cmap='inferno', norm=norm)

        # Colorbar on side
        cbar = plt.colorbar(im, ax=ax, orientation='vertical', fraction=0.03, pad=0.05, shrink=0.95)
        if plot_type == "gamma":
            label = "Intensity [$\mathrm{ph \ cm^{-2} \ s^{-1} \ sr^{-1} \ MeV^{-1}}$]"
        if plot_type == "sync":
            label = "Intensity [$\mathrm{erg \ cm^{-2} \ s^{-1} \ sr^{-1} \ Hz^{-1}}$]"
        cbar.set_label(label, fontsize=12)
        cbar.ax.tick_params(labelsize=12)

        # Axis labels and grid
        ax.set_xlabel("Galactic Longitude",fontsize=16)
        ax.set_ylabel("Galactic Latitude",fontsize=16)
        ax.tick_params(axis='both', labelsize=14)
        ax.grid(color='grey', ls=':', alpha=0.6)

        energy_value = energy[energy_index][0].item()
        if plot_type == "gamma":
            formatted = f"{energy_value:.2f}"
            title = f"{prefix_name} ({formatted} MeV)"
        if plot_type == "sync":
            formatted = f"{energy_value/1e6:.2f}"
            title = f"{prefix_name} ({formatted} MHz)"
        ax.set_title(title, fontsize=16)

        plt.tight_layout()
        plt.savefig(f"{prefix_name}.png")
        plt.show()

        return

class Utils(GalMapsFITS):

    def sum_spectra(self,savefile,input_files):

        """
        Sum multiple spectra. Added files must have the same binning.
        
        Parameters
        ----------
        savefile : str 
            Name of saved .dat file.
        input_files : list 
            List of spectra to add, given as .dat files.
        """

        # Add spectra from list:
        for i in range(len(input_files)):
            df = pd.read_csv(input_files[i], delim_whitespace=True)
            this_energy = df["energy[MeV]"]
            this_spectra = df["flux[MeV/cm^2/s/sr]"]
            if i == 0:
                summed_spectra = this_spectra
            if i > 0:
                summed_spectra += this_spectra

        # Write to file:
            d = {"energy[MeV]":this_energy,"flux[MeV/cm^2/s/sr]":summed_spectra}
            df = pd.DataFrame(data=d)
            df.to_csv(savefile,float_format='%10.5e',index=False,sep="\t",columns=["energy[MeV]", "flux[MeV/cm^2/s/sr]"])
    
        return

    def plot_mult_spectra(self,savefile,input_files,labels,fig_kwargs={},\
            plot_kwargs={},show_plot=True):

        """
        Plot multiple map spectra.
        
        Parameters
        ----------
        savefile : str 
            Name of saved image file.
        input_files : list
            List of input file(s) to plot.
        labels : list 
            List of legend labels corresponding to input files.
            Must have a label for each input file.
        fig_kwargs : dict, optional 
            Pass any kwargs to plt.gca().set()
        plot_kwargs : dict, optional 
            Pass any kwargs to plt.plot().
            Each key must define a list corresponding to input_files. 
        show_plot : boolean, optional 
            Set to False to not show plot. 
        """

        # Setup figure:
        fig = plt.figure(figsize=(9,6))
        ax = plt.gca()
             
        # Check for proper data type:
        if isinstance(input_files,list) == True:
            pass
        else:
            raise TypeError("'input_files' must be a list.")
        
        # Check labels:
        if len(labels) != len(input_files):
            raise ValueError("Must have a label for each input file.")    

        # Plot spectra:
        for i in range(len(input_files)):

            # Check for plot kwargs:
            this_kwargs = {}
            for key in plot_kwargs:
                this_kwargs[key] = plot_kwargs[key][i]
                    
            df = pd.read_csv(input_files[i], delim_whitespace=True)
            this_energy = df["energy[MeV]"]
            this_spectra = df["flux[MeV/cm^2/s/sr]"]
            plt.loglog(this_energy,this_spectra,label=labels[i],**this_kwargs)

        # Option to make dark plot:
        color1 = "white"
        color2 = "black"
        dark_plot = False
        if dark_plot == True:
            color1 = "black"
            color2 = "tan"
        
        plt.ylim(1e-5,1e-1)
        plt.xlabel("Energy [MeV]", fontsize=14, color=color2)
        plt.ylabel("$\mathrm{E^2 \ dN/dE \ [\ MeV \ cm^{-2} \ s^{-1} \ sr^{-1}]}$",fontsize=14, color=color2)
        plt.legend(frameon=True,ncol=2,loc=2,handlelength=2,prop={'size': 9.5})
        plt.xticks(fontsize=14,color=color2)
        plt.yticks(fontsize=14,color=color2)
        ax.tick_params(axis='both',which='major',length=9,color=color2)
        ax.tick_params(axis='both',which='minor',length=5,color=color2)
        ax.set(**fig_kwargs)
        ax.set_facecolor(color1)
        plt.setp(ax.spines.values(), color=color2)
        plt.grid(ls=":",color="grey",alpha=0.3,lw=1)
        plt.savefig(savefile,bbox_inches='tight')
        if show_plot == True:
            plt.show()
            plt.close()

        return
