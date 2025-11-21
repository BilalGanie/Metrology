#!/usr/bin/env python3
"""
Author: Oscar Augusto
Date: 31/07/2024
Description: Initial analysis of the measurements of the sample with one row and three columns.
"""

# Import necessary modules
import numpy as np
import pandas as pd
import re
import matplotlib.pyplot as plt
import mplhep
mplhep.style.use("LHCb2")
import os 
import scipy.linalg


class analysis_n:
    def __init__(self, outputfolder) -> None:
        self.outputfolder = outputfolder
        # Check if the directory already exists
        if not os.path.exists(self.outputfolder):
            # If not, create the directory
            os.makedirs(self.outputfolder)

        pass
    
    def readfile(self, inputfilename) -> None:
        # Set the input filename
        self.inputfilename = inputfilename

        lastlinenumber = 0

        # Open the file for reading
        with open(inputfilename, 'r') as f:
            # Read all lines from the file
            lines = f.readlines()
            # Initialize a counter and a dictionary to store row names and their indices
            counter = 0
            name_row_dict = {}
            # Loop through each line in the file
            for i, line in enumerate(lines):
                # Split the line into parts separated by one or more spaces
                split = re.split("\s+", line)
                # If the line has exactly two parts, store the first part as a key and its index as a value in the dictionary
                if len(split) == 2:
                    name_row_dict[split[0]] = i
                    lastlinenumber = i
            if len(lines) != i:
                name_row_dict["SamplePlanarity"] = len(lines)

        #print(name_row_dict)
        # Initialize a dictionary to store pandas DataFrames
        pd_dict = {}
        first = True

        previous_row = 0
        # Loop through each key in the name-row dictionary
        for key in name_row_dict:

            # Read the file into a pandas DataFrame, using spaces as the separator and specifying column names
            data_laser = 0 

            if "SamplePlanarity" in key:
                data_laser = pd.read_csv(inputfilename, names=["type", "x","y","z"], sep="\s+", skiprows=previous_row+1, nrows=name_row_dict[key]-previous_row-1, index_col=False)
            else:
                data_laser = pd.read_csv(inputfilename, names=["type","index", "x","y","z"], sep="\s+", skiprows=previous_row+1, nrows=name_row_dict[key]-previous_row-1, index_col=False)

            pd_dict[key] = data_laser
            previous_row = name_row_dict[key]
            #print(key, data_laser)

            # If this is the first key, store the rows up to its index in the DataFrame dictionary
            if first :
                pd_dict[key] = data_laser#[:name_row_dict[key]]
                #previous_row = name_row_dict[key]
                first = False
            else:
                # For subsequent keys, store the rows between the previous index and its index in the DataFrame dictionary
                pd_dict[key] = data_laser#[previous_row+1:name_row_dict[key]]
                #previous_row = name_row_dict[key]

        support_pd_list = []
        for key in pd_dict:
            if "Planarity" not in key:
                support_pd_list.append(pd_dict[key])

        self.supportdata = pd.concat(support_pd_list, ignore_index=True, sort=False)
        #print(self.supportdata)

        sample_pd_list = []
        for key in pd_dict:
            if "Planarity" in key:
                sample_pd_list.append(pd_dict[key])

        self.sampledata = pd.concat(sample_pd_list, ignore_index=True, sort=False)
        #print("Sample data:")
        #print(self.sampledata)

        # Store the DataFrame dictionary as a object in the class analysis
        self.data = pd_dict

    def plot_raw_data(self):

            fig = plt.figure()
            ax = fig.add_subplot(projection='3d')

            # Loop through each key in the DataFrame dictionary
            for key in self.data:
                # Plot the x and y columns for each key
                ax.scatter(self.data[key]["x"].astype("float"), self.data[key]["y"].astype("float"), self.data[key]["z"].astype("float"), label=key)

            # Add a legend to the plot
            #plt.legend()

            # Add labels to the x and y axes
            ax.set_xlabel("x(mm)")
            ax.set_ylabel("y(mm)")
            ax.set_zlabel("z(mm)")
            plt.savefig(self.outputfolder+"raw_data.png")
            plt.grid(True)

            plt.clf()

            # Loop through each key in the DataFrame dictionary
            for key in self.data:
                # Plot the x and y columns for each key
                plt.scatter(self.data[key]["x"].astype("float"), self.data[key]["y"].astype("float"), label=key)

            # Add labels to the x and y axes
            plt.xlabel("x(mm)")
            plt.ylabel("y(mm)")

            # Save plot
            plt.savefig(self.outputfolder+"raw_data_xy.png")

            plt.clf()

            # Loop through each key in the DataFrame dictionary
            for key in self.data:
                # Plot the x and y columns for each key
                if "Planarity" not in key:
                    #print(key)
                    plt.plot(self.data[key]["x"].astype("float"), self.data[key]["y"].astype("float"), label=key)

            # Add labels to the x and y axes
            plt.xlabel("x(mm)")
            plt.ylabel("y(mm)")
            plt.grid(True)
            plt.savefig(self.outputfolder+"raw_data_xy_support.png")
            plt.clf()

            # Loop through each key in the DataFrame dictionary
            for key in self.data:
                # Plot the x and y columns for each key
                if "Planarity" in key:
                    plt.plot(self.data[key]["x"], self.data[key]["y"], label=key)

            # Add labels to the x and y axes
            plt.xlabel("x(mm)")
            plt.ylabel("y(mm)")

            # Save plot
            plt.savefig(self.outputfolder+"raw_data_xy_sample.png")

            # 2D XY Plot - for each dataset in XY plane

            plt.clf()
            plt.figure()
            for key in self.data:
                plt.scatter(self.data[key]["y"].astype("float"), self.data[key]["z"].astype("float"), label=key)

            # Add labels and legend for XY plot
            plt.xlabel("y(mm)")
            plt.ylabel("z(mm)")
            #plt.legend()
            plt.title("YZ Plane Distribution of All Data Points")
            plt.grid(True)
            plt.savefig(self.outputfolder + "raw_data_yz_plane.png")
            plt.clf()



    

    def fit_support_plane(self):
        #best fit of the support plane

        A = np.c_[self.supportdata["x"], self.supportdata["y"], np.ones(self.supportdata.shape[0])]
        self.supportplaneparams,_,_,_ = scipy.linalg.lstsq(A, self.supportdata["z"])    # coefficients

        self.supportfitplanez = self.supportplaneparams[0]*self.supportdata["x"] + self.supportplaneparams[1]*self.supportdata["y"] + self.supportplaneparams[2]

    def fit_support_2nOrder(self):
        #best fit of the sample plane

        A = np.c_[self.supportdata["x"], self.supportdata["x"]**2, self.supportdata["y"], self.supportdata["y"]**2, np.ones(self.supportdata.shape[0])]
        self.support2nOrderparams,_,_,_ = scipy.linalg.lstsq(A, self.supportdata["z"])    # coefficients

        plt.clf()
        plt.hist(self.supportdata["z"]-self.support2nOrderparams[0]*self.supportdata["x"] - self.support2nOrderparams[1]*self.supportdata["x"]**2 - self.support2nOrderparams[2]*self.supportdata["y"] - self.support2nOrderparams[3]*self.supportdata["y"]**2 - self.support2nOrderparams[4])
        plt.xlabel("Residuals (mm)")
        plt.savefig(self.outputfolder+"support_2nOrder_residual_hist.png")

    def fit_sample_2nOrder(self):
        #best fit of the sample plane

        mask = self.sampledata["z"] > -0.5
        A = np.c_[self.sampledata["x"][mask], self.sampledata["x"][mask]**2, self.sampledata["y"][mask], self.sampledata["y"][mask]**2, np.ones(self.sampledata[mask].shape[0])]
        self.sample2nOrderparams,_,_,_ = scipy.linalg.lstsq(A, self.sampledata["z"][mask])    # coefficients


    def fit_sample_plane(self):
        #best fit of the sample plane

        mask = self.sampledata["z"] > -0.5

        A = np.c_[self.sampledata["x"][mask], self.sampledata["y"][mask], np.ones(self.sampledata[mask].shape[0])]
        self.sampleplaneparams,_,_,_ = scipy.linalg.lstsq(A, self.sampledata["z"][mask])    # coefficients

        self.samplefitplanez = self.sampleplaneparams[0]*self.sampledata["x"] + self.sampleplaneparams[1]*self.sampledata["y"] + self.sampleplaneparams[2]

 ##############################################################################################################################################################
 ###########################
 ##############################################################################################################################################################

    def calculate_thicness_samdata_supportplane(self):
        """
        Calculate the thickness of the sample data with respect to the support plane (z_sample - z_fit_plane)
        """
        self.sampledata["thickness_supplanefit"] = self.sampledata["z"] - (self.supportplaneparams[0]*self.sampledata["x"] 
                                                                           + self.supportplaneparams[1]*self.sampledata["y"] + self.supportplaneparams[2])

 ##############################################################################################################################################################
 ###########################
 ###############################################################################################################################################################

    def calculate_thicness_samdata_supportplane_mindist(self):
        """
        Calculate the thickness of the sample data with respect to the support plane using the minimum distance between the point and the plane
        """
        self.sampledata["thickness_supplanefit_mindist"] = np.abs(
            self.supportplaneparams[0]*self.sampledata['x'] + 
            self.supportplaneparams[1]*self.sampledata['y'] + 
            -1*self.sampledata['z'] + 
            self.supportplaneparams[2]) / np.sqrt(self.supportplaneparams[0]**2 + self.supportplaneparams[1]**2 + 1) 
        
 ##############################################################################################################################################################
 ###########################
 ###############################################################################################################################################################

    def plot_fitted_planes_thickness(self):

        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')

        # Plot the x and y columns for each key
        ax.scatter(self.supportdata["x"].astype("float"), self.supportdata["y"].astype("float"), self.supportdata["z"].astype("float"), label="Support data")
        ax.scatter(self.sampledata["x"].astype("float"), self.sampledata["y"].astype("float"), self.sampledata["z"].astype("float"), label="Sample data")

        # Plot the fitted planes
        sup_x, sup_y = np.meshgrid([self.supportdata['x'].min(), self.supportdata['x'].max()], [self.supportdata['y'].min(), self.supportdata['y'].max()])
        sup_z = self.supportplaneparams[0]*sup_x + self.supportplaneparams[1]*sup_y + self.supportplaneparams[2]
        ax.plot_surface(sup_x, sup_y, sup_z, label="Support plane")
        sam_x, sam_y = np.meshgrid([self.sampledata['x'].min(), self.sampledata['x'].max()], [self.sampledata['y'].min(), self.sampledata['y'].max()])
        sam_z = self.sampleplaneparams[0]*sam_x + self.sampleplaneparams[1]*sam_y + self.sampleplaneparams[2]
        ax.plot_surface(sam_x, sam_y, sam_z, label="Sample plane")

        # Add a legend to the plot
        #ax.legend()

        # Add labels to the x and y axes
        ax.set_xlabel("x(mm)")
        ax.set_ylabel("y(mm)")
        ax.set_zlabel("z(mm)")

        # Display the plot
        plt.savefig(self.outputfolder+"planefit.png")
        plt.clf()
        

        binWidth = self.sampledata['y'][1] - self.sampledata['y'][0]
        binLength = self.sampledata['x'][1] - self.sampledata['x'][0]

        if binWidth < 0 or (binLength > binWidth and binLength > 0):
            binWidth = binLength
        if binLength < 0 or (binWidth > binLength and binWidth > 0):
            binLength = binWidth 

        custom_bin = [np.arange(self.sampledata['x'].min()-binWidth/2, self.sampledata['x'].max() + binWidth/2, binWidth), np.arange(self.sampledata['y'].min()-binLength/2, self.sampledata['y'].max() +binLength/2,binLength)]

        plt.hist2d(self.sampledata['x'], self.sampledata['y'], weights=self.sampledata['z']-self.samplefitplanez, bins=custom_bin)#self.sampledata['x'].shape[0], self.sampledata['y'].shape[0]))
        plt.xlabel("x(mm)")
        plt.ylabel("y(mm)")
        plt.colorbar(label="Planarity (mm)")
        plt.savefig(self.outputfolder+"sample_planefit_planarity_diff.png")


        

        plt.clf()
        sc = plt.scatter(self.sampledata['x'], 
                         self.sampledata['y'], 
                         cmap='coolwarm', 
                         c=self.sampledata['thickness_supplanefit'], 
                         vmin=self.sampledata['thickness_supplanefit'].mean()-0.10, 
                         vmax=self.sampledata['thickness_supplanefit'].mean()+0.10)
        plt.colorbar(sc, label="Thickness (mm)")
        plt.xlabel("x(mm)")
        plt.ylabel("y(mm)")
        plt.savefig(self.outputfolder+"sample_thickness_supplanefit_scatter_pm01.png")

        plt.clf()
        mask = self.sampledata["z"] > -0.5
        sc = plt.scatter(self.sampledata['x'][mask], 
                         self.sampledata['y'][mask], 
                         cmap='coolwarm', 
                         c=self.sampledata['thickness_supplanefit'][mask]) 
        plt.colorbar(sc, label="Thickness (mm)")
        plt.xlabel("x(mm)")
        plt.ylabel("y(mm)")
        plt.savefig(self.outputfolder+"sample_thickness_supplanefit_scatter.png")

        plt.clf()
        mask = self.sampledata["z"] > -0.5
        sc = plt.scatter(self.sampledata['x'][mask], 
                         self.sampledata['y'][mask], 
                         cmap='coolwarm', 
                         c=self.sampledata['thickness_supplanefit_mindist'][mask]) 
        plt.colorbar(sc, label="Thickness (mm)")
        plt.xlabel("x(mm)")
        plt.ylabel("y(mm)")
        plt.savefig(self.outputfolder+"sample_thickness_supplanefit_mindist_scatter.png")
        

        
        plt.clf()
        plt.hist(self.sampledata['thickness_supplanefit'], bins=30)
        plt.title("Mean: %.3fmm Std: %.3fmm" % (self.sampledata['thickness_supplanefit'].mean(), self.sampledata['thickness_supplanefit'].std()))
        plt.xlabel("Thickness(mm)")
        plt.savefig(self.outputfolder+"sample_thickness_supplanefit_hist.png")

        self.thickness_mean = self.sampledata['thickness_supplanefit'][mask].mean()
        self.thickness_std = self.sampledata['thickness_supplanefit'][mask].std()

        plt.clf()
        mask = self.sampledata["z"] > -0.5
        plt.hist(self.sampledata['thickness_supplanefit'][mask]) 
        plt.title("Mean: %.3fmm Std: %.3fmm" % (self.sampledata['thickness_supplanefit'][mask].mean(), self.sampledata['thickness_supplanefit'][mask].std()))
        plt.xlabel("Thickness(mm)")
        plt.savefig(self.outputfolder+"sample_thickness_supplanefit_hist_masked.png")

        plt.clf()
        sc = plt.scatter(self.sampledata['x'][mask], self.sampledata['y'][mask], cmap='coolwarm', c=(self.sampledata['z']-self.samplefitplanez)[mask])
        plt.colorbar(sc, label='Planarity (mm)')
        plt.xlabel("x(mm)")
        plt.ylabel("y(mm)")
        plt.savefig(self.outputfolder+"sample_planefit_planarity_diff_scatter.png")

        self.planarity_mean = (self.sampledata['z']-self.samplefitplanez)[mask].mean()
        self.planarity_std  = (self.sampledata['z']-self.samplefitplanez)[mask].std()

        plt.clf()
        mask = self.sampledata["z"] > -0.5
        _diff = self.sampledata['z'][mask]-self.samplefitplanez[mask]
        plt.hist(_diff)
        plt.title("Mean: %.3fmm Std: %.3fmm" % (_diff.mean(), _diff.std()))
        plt.xlabel("Planarity(mm)")
        plt.savefig(self.outputfolder+"sample_planefit_planarity_diff_hist.png")
        plt.xlim(-0.1, 0.1)
        plt.bins = 500
        plt.savefig(self.outputfolder+"sample_planefit_planarity_diff_hist_pm01.png")

        plt.clf()
        plt.plot(self.sampledata["x"], self.samplefitplanez, 'o', label="Sample plane")
        plt.plot(self.sampledata['x'], self.sampledata['z'], '.', label="Sample data")
        plt.legend()
        plt.xlabel("x(mm)")
        plt.ylabel("z(mm)")
        plt.savefig(self.outputfolder+"sample_planefit_xz.png")

        plt.clf()
        plt.plot(self.sampledata["y"], self.samplefitplanez, 'o', label="Sample plane")
        plt.plot(self.sampledata['y'], self.sampledata['z'], '.', label="Sample data")
        plt.xlabel("y(mm)")
        plt.ylabel("z(mm)")
        plt.savefig(self.outputfolder+"sample_planefit_yz.png")

        plt.clf()
        _filter = (self.sampledata["x"] < 12.) * (self.sampledata["x"] > 8.)
        _sfilter = (self.supportdata["x"] < 12.) * (self.supportdata["x"] > 8.)
        plt.plot(self.sampledata["y"][_filter], self.samplefitplanez[_filter], 'o', label="Sample plane")
        plt.plot(self.sampledata['y'][_filter], self.sampledata['z'][_filter], '.', label="Sample data")
        plt.plot(self.supportdata["y"][_sfilter], self.supportfitplanez[_sfilter], 'o', label="Support plane")
        plt.plot(self.supportdata['y'][_sfilter], self.supportdata['z'][_sfilter], '.', label="Support data")
        plt.legend()
        plt.grid()
        plt.xlabel("y(mm)")
        plt.ylabel("z(mm)")
        plt.savefig(self.outputfolder+"sample_planefit_yz_08_x_12.png")

        plt.clf()
        _filter = (self.sampledata["y"] < 12.) * (self.sampledata["y"] > 8.)
        _sfilter = (self.supportdata["y"] < 12.) * (self.supportdata["y"] > 8.)
        plt.plot(self.sampledata["x"][_filter], self.samplefitplanez[_filter], 'o', label="Sample plane")
        plt.plot(self.sampledata['x'][_filter], self.sampledata['z'][_filter], '.', label="Sample data")
        plt.plot(self.supportdata["x"][_sfilter], self.supportfitplanez[_sfilter], 'o', label="Support plane")
        plt.plot(self.supportdata['x'][_sfilter], self.supportdata['z'][_sfilter], '.', label="Support data")
        plt.legend()
        plt.grid()
        plt.xlabel("x(mm)")
        plt.ylabel("z(mm)")
        plt.savefig(self.outputfolder+"sample_planefit_xz_08_y_12.png")

        plt.clf()
        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')
        ax.plot_surface(sam_x, sam_y, sam_z, label="Sample plane")
        ax.scatter(self.sampledata["x"].astype("float"), self.sampledata["y"].astype("float"), self.sampledata["z"].astype("float"), label="Sample data")
        #plt.show()
        plt.savefig(self.outputfolder+"sample_planefit.png")


        plt.clf()
        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')
        ax.plot_surface(sup_x, sup_y, sup_z, label="Support plane")
        ax.scatter(self.supportdata["x"].astype("float"), self.supportdata["y"].astype("float"), self.supportdata["z"].astype("float"), label="Support data")
        plt.savefig(self.outputfolder+"support_planefit.png")



def run_analysis(inputfile="files/New_pocofoam_sample/Full_sample/AllComp_Full_Sample_titanium_3x5_side1_1.txt", 
                 outputfolder="files/New_pocofoam_sample/Full_sample/AllComp_Full_Sample_titanium_3x5_side1_1"):

    _my_analysis = analysis_n(outputfolder)

    _my_analysis.readfile(inputfile)
    _my_analysis.plot_raw_data()
    _my_analysis.fit_support_plane()
    _my_analysis.fit_sample_plane()
    _my_analysis.calculate_thicness_samdata_supportplane()
    _my_analysis.calculate_thicness_samdata_supportplane_mindist()
    _my_analysis.plot_fitted_planes_thickness()

    return {inputfile.split("/")[-1][:-4] : 
            {
                "planarity_mean": _my_analysis.planarity_mean,
                "planarity_std": _my_analysis.planarity_std,
                "thickness_mean": _my_analysis.thickness_mean,
                "thickness_std": _my_analysis.thickness_std,
                }}

def run_analysis_per_folder(dir_name="files/New_pocofoam_sample/Full_sample/"):
    summary_dict = {}
    # Use os.listdir to get the contents of the directory
    for filename in os.listdir(dir_name):
        if "_Sum" not in filename:
            print(filename)
            outputfolder = "files/New_pocofoam_sample/Full_sample/"+filename[:-4]+"/"
            inputfilename = dir_name + filename
            print("RUNNING analysis for: %s || %s" % (inputfilename, outputfolder))
            # Set the input filename
            summary_dict.update(run_analysis(inputfilename, outputfolder))

    
def main():
    
    # Run analysis on Allcomp samples
    run_analysis_per_folder("files/New_pocofoam_sample/Full_sample/")

if __name__ == "__main__":
    main()








