import logging
import os
import qt
from typing import Annotated, Optional

import vtk

import slicer
from slicer.i18n import tr as _
from slicer.i18n import translate
from slicer.ScriptedLoadableModule import *
from slicer.util import VTKObservationMixin
from slicer.parameterNodeWrapper import (
    parameterNodeWrapper,
    WithinRange,
)

from slicer import vtkMRMLScalarVolumeNode


#
# CutPlanning
#


class CutPlanning(ScriptedLoadableModule):
    """Uses ScriptedLoadableModule base class, available at:
    https://github.com/Slicer/Slicer/blob/main/Base/Python/slicer/ScriptedLoadableModule.py
    """

    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = _("CutPlanning")  # TODO: make this more human readable by adding spaces
        # TODO: set categories (folders where the module shows up in the module selector)
        self.parent.categories = [translate("qSlicerAbstractCoreModule", "Course Modules")]
        self.parent.dependencies = []  # TODO: add here list of module names that this module requires
        self.parent.contributors = ["John Doe (AnyWare Corp.)"]  # TODO: replace with "Firstname Lastname (Organization)"
        # TODO: update with short description of the module and a link to online module documentation
        # _() function marks text as translatable to other languages
        self.parent.helpText = _("""
This is an example of scripted loadable module bundled in an extension.
See more information in <a href="https://github.com/organization/projectname#CutPlanning">module documentation</a>.
""")
        # TODO: replace with organization, grant and thanks
        self.parent.acknowledgementText = _("""
This file was originally developed by Jean-Christophe Fillion-Robin, Kitware Inc., Andras Lasso, PerkLab,
and Steve Pieper, Isomics, Inc. and was partially funded by NIH grant 3P41RR013218-12S1.
""")

        # Additional initialization step after application startup is complete
        slicer.app.connect("startupCompleted()", registerSampleData)


#
# Register sample data sets in Sample Data module
#


def registerSampleData():
    """Add data sets to Sample Data module."""
    # It is always recommended to provide sample data for users to make it easy to try the module,
    # but if no sample data is available then this method (and associated startupCompeted signal connection) can be removed.

    import SampleData

    iconsPath = os.path.join(os.path.dirname(__file__), "Resources/Icons")

    # To ensure that the source code repository remains small (can be downloaded and installed quickly)
    # it is recommended to store data sets that are larger than a few MB in a Github release.

    # CutPlanning1
    SampleData.SampleDataLogic.registerCustomSampleDataSource(
        # Category and sample name displayed in Sample Data module
        category="CutPlanning",
        sampleName="CutPlanning1",
        # Thumbnail should have size of approximately 260x280 pixels and stored in Resources/Icons folder.
        # It can be created by Screen Capture module, "Capture all views" option enabled, "Number of images" set to "Single".
        thumbnailFileName=os.path.join(iconsPath, "CutPlanning1.png"),
        # Download URL and target file name
        uris="https://github.com/Slicer/SlicerTestingData/releases/download/SHA256/998cb522173839c78657f4bc0ea907cea09fd04e44601f17c82ea27927937b95",
        fileNames="CutPlanning1.nrrd",
        # Checksum to ensure file integrity. Can be computed by this command:
        #  import hashlib; print(hashlib.sha256(open(filename, "rb").read()).hexdigest())
        checksums="SHA256:998cb522173839c78657f4bc0ea907cea09fd04e44601f17c82ea27927937b95",
        # This node name will be used when the data set is loaded
        nodeNames="CutPlanning1",
    )

    # CutPlanning2
    SampleData.SampleDataLogic.registerCustomSampleDataSource(
        # Category and sample name displayed in Sample Data module
        category="CutPlanning",
        sampleName="CutPlanning2",
        thumbnailFileName=os.path.join(iconsPath, "CutPlanning2.png"),
        # Download URL and target file name
        uris="https://github.com/Slicer/SlicerTestingData/releases/download/SHA256/1a64f3f422eb3d1c9b093d1a18da354b13bcf307907c66317e2463ee530b7a97",
        fileNames="CutPlanning2.nrrd",
        checksums="SHA256:1a64f3f422eb3d1c9b093d1a18da354b13bcf307907c66317e2463ee530b7a97",
        # This node name will be used when the data set is loaded
        nodeNames="CutPlanning2",
    )


#
# CutPlanningParameterNode
#


@parameterNodeWrapper
class CutPlanningParameterNode:
    """
    The parameters needed by module.

    inputVolume - The volume to threshold.
    imageThreshold - The value at which to threshold the input volume.
    invertThreshold - If true, will invert the threshold.
    thresholdedVolume - The output volume that will contain the thresholded volume.
    invertedVolume - The output volume that will contain the inverted thresholded volume.
    """

    inputVolume: vtkMRMLScalarVolumeNode
    imageThreshold: Annotated[float, WithinRange(-100, 500)] = 100
    invertThreshold: bool = False
    thresholdedVolume: vtkMRMLScalarVolumeNode
    invertedVolume: vtkMRMLScalarVolumeNode


#
# CutPlanningWidget
#


class CutPlanningWidget(ScriptedLoadableModuleWidget, VTKObservationMixin):
    """Uses ScriptedLoadableModuleWidget base class, available at:
    https://github.com/Slicer/Slicer/blob/main/Base/Python/slicer/ScriptedLoadableModule.py
    """

    def __init__(self, parent=None) -> None:
        """Called when the user opens the module the first time and the widget is initialized."""
        ScriptedLoadableModuleWidget.__init__(self, parent)
        VTKObservationMixin.__init__(self)  # needed for parameter node observation
        self.logic = None
        self._parameterNode = None
        self._parameterNodeGuiTag = None

    def setup(self) -> None:
        """Called when the user opens the module the first time and the widget is initialized."""
        ScriptedLoadableModuleWidget.setup(self)

        # Load widget from .ui file (created by Qt Designer).
        # Additional widgets can be instantiated manually and added to self.layout.
        uiWidget = slicer.util.loadUI(self.resourcePath("UI/CutPlanning.ui"))
        self.layout.addWidget(uiWidget)
        self.ui = slicer.util.childWidgetVariables(uiWidget)

        # Set scene in MRML widgets. Make sure that in Qt designer the top-level qMRMLWidget's
        # "mrmlSceneChanged(vtkMRMLScene*)" signal in is connected to each MRML widget's.
        # "setMRMLScene(vtkMRMLScene*)" slot.
        uiWidget.setMRMLScene(slicer.mrmlScene)
        
        # Set up the qMRMLSubjectHierarchyTreeView
        self.ui.markupTreeView.setMRMLScene(slicer.mrmlScene)

        # Create logic class. Logic implements all computations that should be possible to run
        # in batch mode, without a graphical user interface.
        self.logic = CutPlanningLogic()

        # Connections

        # These connections ensure that we update parameter node when scene is closed
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.StartCloseEvent, self.onSceneStartClose)
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.EndCloseEvent, self.onSceneEndClose)

        # Buttons
        # self.ui.applyButton.connect("clicked(bool)", self.onApplyButton)
        self.ui.drawCurve_Button.connect("clicked(bool)", self.onDrawCurve_Button)
        self.ui.drawNoCutZone_Button.connect("clicked(bool)", self.onDrawNoCutZone_Button)
        self.ui.importTestSurface_Button.connect("clicked(bool)", self.onImportTestSurface_Button)
        self.ui.resample_Button.connect("clicked(bool)", self.onResample_Button)
        self.ui.resample_Button1.connect("clicked(bool)", self.onResample_Button1)
        self.ui.updateZoneSize_Button.connect("clicked(bool)", self.onUpdateZoneSize_Button)
        self.ui.exportFiles_Button.connect("clicked(bool)", self.onExportFiles_Button)

        # Make sure parameter node is initialized (needed for module reload)
        self.initializeParameterNode()

    def cleanup(self) -> None:
        """Called when the application closes and the module widget is destroyed."""
        self.removeObservers()

    def enter(self) -> None:
        """Called each time the user opens this module."""
        # Make sure parameter node exists and observed
        self.initializeParameterNode()

    def exit(self) -> None:
        """Called each time the user opens a different module."""
        # Do not react to parameter node changes (GUI will be updated when the user enters into the module)
        if self._parameterNode:
            self._parameterNode.disconnectGui(self._parameterNodeGuiTag)
            self._parameterNodeGuiTag = None
            self.removeObserver(self._parameterNode, vtk.vtkCommand.ModifiedEvent, self._checkCanApply)

    def onSceneStartClose(self, caller, event) -> None:
        """Called just before the scene is closed."""
        # Parameter node will be reset, do not use it anymore
        self.setParameterNode(None)

    def onSceneEndClose(self, caller, event) -> None:
        """Called just after the scene is closed."""
        # If this module is shown while the scene is closed then recreate a new parameter node immediately
        if self.parent.isEntered:
            self.initializeParameterNode()

    def initializeParameterNode(self) -> None:
        """Ensure parameter node exists and observed."""
        # Parameter node stores all user choices in parameter values, node selections, etc.
        # so that when the scene is saved and reloaded, these settings are restored.

        self.setParameterNode(self.logic.getParameterNode())

        # Select default input nodes if nothing is selected yet to save a few clicks for the user
        if not self._parameterNode.inputVolume:
            firstVolumeNode = slicer.mrmlScene.GetFirstNodeByClass("vtkMRMLScalarVolumeNode")
            if firstVolumeNode:
                self._parameterNode.inputVolume = firstVolumeNode

    def setParameterNode(self, inputParameterNode: Optional[CutPlanningParameterNode]) -> None:
        """
        Set and observe parameter node.
        Observation is needed because when the parameter node is changed then the GUI must be updated immediately.
        """

        if self._parameterNode:
            self._parameterNode.disconnectGui(self._parameterNodeGuiTag)
            self.removeObserver(self._parameterNode, vtk.vtkCommand.ModifiedEvent, self._checkCanApply)
        self._parameterNode = inputParameterNode
        if self._parameterNode:
            # Note: in the .ui file, a Qt dynamic property called "SlicerParameterName" is set on each
            # ui element that needs connection.
            self._parameterNodeGuiTag = self._parameterNode.connectGui(self.ui)
            self.addObserver(self._parameterNode, vtk.vtkCommand.ModifiedEvent, self._checkCanApply)
            self._checkCanApply()

    def _checkCanApply(self, caller=None, event=None) -> None:
       
        self.ui.drawNoCutZone_Button.toolTip = _("Draw No Cut Zone")
        self.ui.drawNoCutZone_Button.enabled = True
        self.ui.drawCurve_Button.toolTip = _("Draw Curve")
        self.ui.drawCurve_Button.enabled = True
        self.ui.importTestSurface_Button.toolTip = _("Import the selected surface file.")
        self.ui.importTestSurface_Button.enabled = True
        self.ui.resample_Button.toolTip = _("Resample Curve with X points")
        self.ui.resample_Button.enabled = True
        self.ui.resample_Button1.toolTip = _("Resample Curve with X points")
        self.ui.resample_Button1.enabled = True
        self.ui.updateZoneSize_Button.toolTip = _("Update zone size")
        self.ui.updateZoneSize_Button.enabled = True     
        self.ui.exportFiles_Button.toolTip = _("Exports the skull surface as a .obj and the curves as .json")
        self.ui.exportFiles_Button.enabled = True     
  
    def onDrawCurve_Button(self) -> None:
        """ Starts placing control points for a Markup Curve that snaps to the 3D model surface"""
        with slicer.util.tryWithErrorDisplay(_("Failed to compute results."), waitCursor=True):
            
            print(self.ui.markupTreeView.currentItem())
            #load the markups module
            slicer.util.selectModule("Markups") 
            
            #set the settings and start drawing a curve
            #SLicer/Modules/Loadable/Markups/Resources/UI/qSlicerMarkupsModule.ui
            #Slicer/Modules/Loadable/Markups/Widgets/Resources/UI/qMRMLMarkupsCurveSettingsWidget.ui
            #Modules/Loadable/Markups/Resources/UI/qSlicerMarkupsSettingsPanel.ui
            markupsWidget = slicer.util.getModuleWidget("Markups")
            curveButton = markupsWidget.findChild("QPushButton", "CreateCurvePushButton")
            curveType = markupsWidget.findChild("QComboBox","curveTypeComboBox") 
            curveConstrain = markupsWidget.findChild("qMRMLNodeComboBox", "modelNodeSelector")
            curveColor = markupsWidget.findChild("ctkColorPickerButton", "selectedColorPickerButton")
            curveButton.click() # start drawing a curve
            curveType.setCurrentIndex(1) #set curve Type to spline
            curveConstrain.setCurrentNodeIndex(0) # constrain points to open model
            curveColor.setColor(qt.QColor(135,86,146))
            
            #this keeps you on the custom CutPlanning Module
            slicer.util.selectModule("CutPlanning")

    def onDrawNoCutZone_Button(self) -> None:
        """Run processing when user clicks "Draw No Cut Zone" button."""
        with slicer.util.tryWithErrorDisplay(_("Failed to compute results."), waitCursor=True):
                       
            #load the markups module
            slicer.util.selectModule("Markups") 
            
            #set the settings and start drawing a curve
            #SLicer/Modules/Loadable/Markups/Resources/UI/qSlicerMarkupsModule.ui
            #Slicer/Modules/Loadable/Markups/Widgets/Resources/UI/qMRMLMarkupsCurveSettingsWidget.ui
            #Modules/Loadable/Markups/Resources/UI/qSlicerMarkupsSettingsPanel.ui
            markupsWidget = slicer.util.getModuleWidget("Markups")
            curveButton = markupsWidget.findChild("QPushButton", "CreateCurvePushButton")
            curveType = markupsWidget.findChild("QComboBox","curveTypeComboBox") 
            curveConstrain = markupsWidget.findChild("qMRMLNodeComboBox", "modelNodeSelector")
            curveColor = markupsWidget.findChild("ctkColorPickerButton", "selectedColorPickerButton")
            curveGlyphAbs = markupsWidget.findChild("QPushButton", "glyphSizeIsAbsoluteButton")
            
            curveButton.click() # start drawing a curve
            curveType.setCurrentIndex(1) #set curve Type to spline
            curveConstrain.setCurrentNodeIndex(0) # constrain points to open model
            curveColor.setColor(qt.QColor(210,4,45))
            curveGlyphAbs.click()
           
            #this keeps you on the custom CutPlanning Module
            slicer.util.selectModule("CutPlanning")

    def onImportTestSurface_Button(self) -> None:
        """import the selected surface file"""
        #check if there is already a surface
        skull = slicer.util.getNodesByClass("vtkMRMLModelNode")
        if len(skull) >= 4:
            qt.QMessageBox.information(slicer.util.mainWindow(), 'Warning', "Delete existing surface before importing a new one")
            return
        
        testSurface = self.ui.inputFileName.currentText
        testSurfacePath = os.path.join(self.resourcePath(f"Data/{testSurface}"))
        testSurfaceNode = slicer.util.loadModel(testSurfacePath)
        
        if testSurfaceNode:
            testSurfaceNode.SetName(testSurface[:-4]) #name of the model, remove the .stl at the end of the file name
            displayNode = testSurfaceNode.GetDisplayNode() #gets the display information: https://apidocs.slicer.org/v4.8/classvtkMRMLDisplayNode.html
            displayNode.SetColor(0.91, 0.87, 0.8) #sets it to a bone looking colour
            slicer.util.setSliceViewerLayers(background=None, foreground=None, label=None)
            slicer.util.resetThreeDViews()
            slicer.util.infoDisplay("Sample skull loaded successfully!")
        else:
            slicer.util.errorDisplay("Failed to load skull model.")
    
    def onResample_Button(self) -> None:
        """Resample the cut path curve to X number of points"""
        #load the markups module
        slicer.util.selectModule("Markups")
        
        markupsWidget = slicer.util.getModuleWidget("Markups")
        userResample = self.ui.resamplePoints.value
        curveResample = markupsWidget.findChild("ctkDoubleSpinBox", "resampleCurveNumerOfOutputPointsSpinBox")
        resampleButton = markupsWidget.findChild("QPushButton", "resampleCurveButton")
        curveResample.setValue(userResample)
        resampleButton.click()

        slicer.util.selectModule("CutPlanning")
        
    def onResample_Button1(self) -> None:
        """Resample the no go zone to X number of points"""
        #load the markups module
        slicer.util.selectModule("Markups")
            
        markupsWidget = slicer.util.getModuleWidget("Markups")
        userResample = self.ui.resamplePoints1.value
        curveResample = markupsWidget.findChild("ctkDoubleSpinBox", "resampleCurveNumerOfOutputPointsSpinBox")
        resampleButton = markupsWidget.findChild("QPushButton", "resampleCurveButton")
        curveResample.setValue(userResample)
        resampleButton.click()

        slicer.util.selectModule("CutPlanning")
        
    def onUpdateZoneSize_Button(self) -> None:
        """Resizes the no-go zone size"""
        #load the markups module
        slicer.util.selectModule("Markups")
        
        markupsWidget = slicer.util.getModuleWidget("Markups")
        userWidth = self.ui.noCutZoneSize.value
        curveGlyphVal = markupsWidget.findChild("qMRMLSliderWidget", "glyphSizeSliderWidget")
        curveWidthPer = markupsWidget.findChild("ctkSliderWidget", "curveLineThicknessSliderWidget")
        curveGlyphVal.setValue(userWidth*1.25) #set the glyph width to be 1.5x the size of the zone
        curveWidthPer.setValue(80) #50% of glyph width to recover user specified size
        
        slicer.util.selectModule("CutPlanning")

    def onExportFiles_Button(self) -> None:
        """Exports files: skull to .obj and curves to .json"""
        
        #get the curve and model nodes to be exported
        curves = slicer.util.getNodesByClass("vtkMRMLMarkupsCurveNode") #get all the curves
        skull = slicer.util.getNodesByClass("vtkMRMLModelNode") #get the skull model. there should only be 1, but it also has the three 2D slice views so take only the last file (ie. skull[3])
                
        # exit export if use doest have both surface and paths
        if len(skull) != 4 and not curves:
            qt.QMessageBox.information(slicer.util.mainWindow(), 'Export Error', "There is no data to export")
            return
        elif not curves:
            qt.QMessageBox.information(slicer.util.mainWindow(), 'Export Error', "You do not have any curves to export")
            return
        elif len(skull) != 4:
            qt.QMessageBox.information(slicer.util.mainWindow(), 'Export Error', "You need a surface. Curves cannot be exported on their own")
            return
         
        #get the name of the model being used
        model = self.ui.inputFileName.currentText
        modelName = model[:-4] 
        
        #check if the data Folder exists for this part already
        existingDataFolders = os.listdir(self.resourcePath("Data Sets")) # get a list of existing folders in the Data Sets directory
        exportFilePath = os.path.join(self.resourcePath(f"Data Sets/{modelName}"))
        
        dataFolderExists = False
        if existingDataFolders:
            for folder in existingDataFolders:
                if os.path.isdir(os.path.join(exportFilePath)):
                    dataFolderExists = True
        
        # if the data folder doesn't exist, create it
        if not dataFolderExists:
            print("Hello")
            os.makedirs(exportFilePath)
               
        #create subfolder with curves. increment the cut plan by 1 each time
        prefix = "Cut Plan_"
        folders = os.listdir(exportFilePath) #get a list of folders in the destination path
        existingCutPlan = []
        for folder in folders: #find the existing "Cut Plan_X" folder
            if os.path.isdir(os.path.join(exportFilePath, folder)) and folder.startswith(prefix):
                existingCutPlan.append(folder)
        if existingCutPlan:
            next_num = int(existingCutPlan[-1][-3:]) + 1
            newFolderName = f"{prefix}{next_num:03d}"
        else:
            newFolderName = f"{prefix}000"
            
        newFolderPath = os.path.join(exportFilePath, newFolderName)
        os.makedirs(newFolderPath)
            
        for num, curve in enumerate(curves):
            curveFilePath = os.path.join(newFolderPath, f"curve{num}.json")
            slicer.util.saveNode(curve, curveFilePath)
        
        skullFilePath = os.path.join(exportFilePath, f"{modelName}.obj")
        slicer.util.exportNode(skull[3], skullFilePath)

        str_Result = self.logic.obtainStr()
        qt.QMessageBox.information(slicer.util.mainWindow(), 'Done!', str_Result)
#
# CutPlanningLogic
#


class CutPlanningLogic(ScriptedLoadableModuleLogic):
    """This class should implement all the actual
    computation done by your module.  The interface
    should be such that other python code can import
    this class and make use of the functionality without
    requiring an instance of the Widget.
    Uses ScriptedLoadableModuleLogic base class, available at:
    https://github.com/Slicer/Slicer/blob/main/Base/Python/slicer/ScriptedLoadableModule.py
    """

    def __init__(self) -> None:
        """Called when the logic class is instantiated. Can be used for initializing member variables."""
        ScriptedLoadableModuleLogic.__init__(self)

    def getParameterNode(self):
        return CutPlanningParameterNode(super().getParameterNode())

    def process(self,
                inputVolume: vtkMRMLScalarVolumeNode,
                outputVolume: vtkMRMLScalarVolumeNode,
                imageThreshold: float,
                invert: bool = False,
                showResult: bool = True) -> None:
        """
        Run the processing algorithm.
        Can be used without GUI widget.
        :param inputVolume: volume to be thresholded
        :param outputVolume: thresholding result
        :param imageThreshold: values above/below this threshold will be set to 0
        :param invert: if True then values above the threshold will be set to 0, otherwise values below are set to 0
        :param showResult: show output volume in slice viewers
        """

        if not inputVolume or not outputVolume:
            raise ValueError("Input or output volume is invalid")

        import time

        startTime = time.time()
        logging.info("Processing started")

        # Compute the thresholded output volume using the "Threshold Scalar Volume" CLI module
        cliParams = {
            "InputVolume": inputVolume.GetID(),
            "OutputVolume": outputVolume.GetID(),
            "ThresholdValue": imageThreshold,
            "ThresholdType": "Above" if invert else "Below",
        }
        cliNode = slicer.cli.run(slicer.modules.thresholdscalarvolume, None, cliParams, wait_for_completion=True, update_display=showResult)
        # We don't need the CLI module node anymore, remove it to not clutter the scene with it
        slicer.mrmlScene.RemoveNode(cliNode)

        stopTime = time.time()
        logging.info(f"Processing completed in {stopTime-startTime:.2f} seconds")

    def obtainStr(self):
        """ To  be called without GUI **Widget. """
        return "Data was saved to C:.../Osteotomy Planning GUI/CutPlanning/Resources/Data Sets folder"
#
# CutPlanningTest
#


class CutPlanningTest(ScriptedLoadableModuleTest):
    """
    This is the test case for your scripted module.
    Uses ScriptedLoadableModuleTest base class, available at:
    https://github.com/Slicer/Slicer/blob/main/Base/Python/slicer/ScriptedLoadableModule.py
    """

    def setUp(self):
        """Do whatever is needed to reset the state - typically a scene clear will be enough."""
        slicer.mrmlScene.Clear()

    def runTest(self):
        """Run as few or as many tests as needed here."""
        self.setUp()
        self.test_CutPlanning1()

    def test_CutPlanning1(self):
        """Ideally you should have several levels of tests.  At the lowest level
        tests should exercise the functionality of the logic with different inputs
        (both valid and invalid).  At higher levels your tests should emulate the
        way the user would interact with your code and confirm that it still works
        the way you intended.
        One of the most important features of the tests is that it should alert other
        developers when their changes will have an impact on the behavior of your
        module.  For example, if a developer removes a feature that you depend on,
        your test should break so they know that the feature is needed.
        """

        self.delayDisplay("Starting the test")

        # Get/create input data

        import SampleData

        registerSampleData()
        inputVolume = SampleData.downloadSample("CutPlanning1")
        self.delayDisplay("Loaded test data set")

        inputScalarRange = inputVolume.GetImageData().GetScalarRange()
        self.assertEqual(inputScalarRange[0], 0)
        self.assertEqual(inputScalarRange[1], 695)

        outputVolume = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode")
        threshold = 100

        # Test the module logic

        logic = CutPlanningLogic()

        # Test algorithm with non-inverted threshold
        logic.process(inputVolume, outputVolume, threshold, True)
        outputScalarRange = outputVolume.GetImageData().GetScalarRange()
        self.assertEqual(outputScalarRange[0], inputScalarRange[0])
        self.assertEqual(outputScalarRange[1], threshold)

        # Test algorithm with inverted threshold
        logic.process(inputVolume, outputVolume, threshold, False)
        outputScalarRange = outputVolume.GetImageData().GetScalarRange()
        self.assertEqual(outputScalarRange[0], inputScalarRange[0])
        self.assertEqual(outputScalarRange[1], inputScalarRange[1])

        self.delayDisplay("Test passed")
        
        # Test the module logic
        logic = CutPlanningLogic()
        str_Result = logic.obtainStr()
        self.assertIsNotNone(str_Result)
        self.delayDisplay('Test Passed')
